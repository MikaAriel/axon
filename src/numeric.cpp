#include <axon/runtime.hpp>
#include "numeric_calibration.hpp"
#include "numeric_module.hpp"
#include "numeric_kernel.hpp"
#include "numeric_workspace.hpp"
#include "paired.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <sched.h>
#include <sstream>
#include <string_view>
#include <utility>

namespace axon {
namespace {
using namespace detail::validation;
using U = std::uint64_t;
using detail::internal_kernel;
constexpr const char* names[] = {"auto", "axon", "openblas", "onemkl"};
constexpr const char* operations[] = {"", "matmul", "fft", "ifft", "rfft", "irfft"};
constexpr const char* caches[] = {"disabled", "hit", "written", "unavailable"};

bool automatic_trials(const RuntimeOptions& options, const NumericOptions& o) {
    return !o.provider && !o.kernel && options.optimization == Optimization::automatic &&
           (options.calibration_budget_bytes || !options.cache_directory.empty()) && (options.tune_kernels ||
           (!o.axon_only && options.pool_policy != PoolPolicy::required));
}

bool is_real(const NumericOptions& o) { return o.op >= AXON_NUMERIC_RFFT; }
bool inverse(const NumericOptions& o) {
    return o.op == AXON_NUMERIC_IFFT || o.op == AXON_NUMERIC_IRFFT;
}

void check(int status, const char* message) {
    if (status) throw NumericError(status, message);
}

template<class T>
void normalize(NumericOptions& o) {
    if (o.op == AXON_NUMERIC_MATMUL) {
        if (o.inplace || o.twiddles || o.twiddle_count)
            throw NumericError(AXON_BAD_LAYOUT, "invalid matmul options");
        if (!o.lda) o.lda = o.k;
        if (!o.ldb) o.ldb = o.n;
        check(product_shape<T>(o.m, o.n, o.k, o.lda, o.ldb), "invalid matmul shape or strides");
        return;
    }
    if (o.m || o.k || o.lda || o.ldb || (o.inplace && is_real(o)) ||
        (!o.twiddles && o.twiddle_count) || (o.twiddles && o.provider >= AXON_NUMERIC_OPENBLAS))
        throw NumericError(AXON_BAD_LAYOUT, "invalid FFT options");
    check(length_status<T>(o.n), "unsupported FFT length");
    if (o.twiddles)
        check(buffer_status(static_cast<T*>(o.twiddles), o.twiddle_count, o.n), "invalid FFT table");
}

// One descriptor per simultaneous call. Excess callers wait without
// allocating scratch descriptors or modifying a vendor's global settings.
struct Descriptors {
    const detail::NumericProvider* api{};
    std::vector<void*, memory::BudgetAllocator<void*>> states;
    explicit Descriptors(const std::shared_ptr<memory::MemoryBudget>& budget)
        : states(memory::BudgetAllocator<void*>{budget}) {}
    mutable std::mutex mutex;
    mutable std::condition_variable ready;
    mutable U available{};

    ~Descriptors() {
        for (auto* state : states) api->destroy_fft(state);
    }
    bool prepare(const detail::NumericProvider* provider, const NumericOptions& o) {
        api = provider;
        states.reserve(o.slots);
        for (unsigned i = 0; i < o.slots; ++i) {
            void* state{};
            if (!api->create_fft || api->create_fft(o.precision, int(o.n), is_real(o), inverse(o),
                                                    o.inplace, &state) || !state) return false;
            states.push_back(state);
            available |= U{1} << i;
        }
        return true;
    }
    std::optional<int> run(const void* input, void* output, bool wait) const {
        std::unique_lock lock(mutex);
        if (!wait && !available) return {};
        if (wait) ready.wait(lock, [&] { return available != 0; });
        const auto index = std::countr_zero(available);
        available &= available - 1;
        lock.unlock();
        int status = api->fft(states[index], input, output);
        lock.lock();
        available |= U{1} << index;
        lock.unlock();
        ready.notify_one();
        return status;
    }
};

struct Operation {
    NumericOptions o{};
    detail::NumericExtents counts;
    detail::NumericModule module;
    std::shared_ptr<detail::CpuSlots> cpu_slots;
    Descriptors descriptors;
    detail::NumericKernel bound;
    std::optional<detail::NumericStorage> owned;
    const void* table{};

    Operation(NumericOptions shape, const std::shared_ptr<memory::MemoryBudget>& budget)
        : o(shape), counts(shape), descriptors(budget) {}

    const char* kernel_name() const noexcept {
        if (!module.api) return bound.name;
        if (o.op != AXON_NUMERIC_MATMUL) return "dfti";
        return o.n == 1 ? "cblas_gemv" : "cblas";
    }

    template<class T>
    void prepare_axon(const std::shared_ptr<memory::MemoryBudget>& budget) {
        if (o.op == AXON_NUMERIC_MATMUL) return;
        auto* data = static_cast<T*>(o.twiddles);
        if (!data) {
            owned.emplace(o.n * sizeof(T), budget);
            data = static_cast<T*>(owned->data());
        }
        int status;
        if constexpr (std::is_same_v<T, float>) status = axon_math_fft_prepare_f32(o.n, data, o.n);
        else status = axon_math_fft_prepare_f64(o.n, data, o.n);
        check(status, "FFT table preparation failed");
        table = data;
    }

    template<class T>
    int check_buffers(const T* a, U ac, const T* b, U bc, T* out, U oc) const noexcept {
        if (o.op == AXON_NUMERIC_MATMUL)
            return product(o.m,o.n,o.k,a,ac,o.lda,b,bc,o.ldb,out,oc);
        if (b || bc) return AXON_BAD_LAYOUT;
        if (int s = buffer_status(a, ac, counts.a)) return s;
        if (int s = buffer_status(out, oc, counts.out)) return s;
        if (o.inplace ? a != out : overlaps(a, ac, out, oc)) return AXON_ALIAS;
        const auto* roots = static_cast<const T*>(table ? table : o.twiddles);
        if (roots && (overlaps(roots, o.n, a, ac) || overlaps(roots, o.n, out, oc))) return AXON_ALIAS;
        return AXON_OK;
    }

    int validate(const void* a, U ac, const void* b, U bc, void* out, U oc) const noexcept {
        if (o.precision == 32)
            return check_buffers(static_cast<const float*>(a),ac,static_cast<const float*>(b),bc,
                                 static_cast<float*>(out),oc);
        return check_buffers(static_cast<const double*>(a),ac,static_cast<const double*>(b),bc,
                             static_cast<double*>(out),oc);
    }

    std::optional<int> execute(const void* a, U ac, const void* b, U bc, void* out, U oc,
                               bool checked, bool wait = true) const noexcept try {
        if (checked)
            if (const auto status = validate(a, ac, b, bc, out, oc)) return status;
        if (o.op == AXON_NUMERIC_MATMUL) {
            if (!module.api) {
                bound.run(o, nullptr, a, b, out);
                return AXON_OK;
            }
            if (o.vendor_threads > 1) {
                cpu_set_t mask{};
                if (sched_getaffinity(0, sizeof(mask), &mask) ||
                    unsigned(CPU_COUNT(&mask)) < o.vendor_threads) return AXON_NUMERIC_UNAVAILABLE;
                if (!cpu_slots->try_acquire(o.vendor_threads)) return {};
                const int status = module.threaded_matmul(o.vendor_threads, o.precision, int(o.m),
                    int(o.n), int(o.k), a, int(o.lda), b, int(o.ldb), out);
                cpu_slots->release(o.vendor_threads);
                return status;
            }
            return module.api->matmul(o.precision,int(o.m),int(o.n),int(o.k),a,int(o.lda),b,int(o.ldb),out);
        }
        if (module.api) return descriptors.run(a, out, wait);
        bound.run(o, table, a, b, out);
        return AXON_OK;
    } catch (...) { return AXON_INTERNAL; }

    static int trial(void* context, bool validate, const void* a, const void* b, void* out) noexcept {
        auto& op = *static_cast<Operation*>(context);
        return op.execute(a,op.counts.a,b,op.counts.b,out,op.counts.out,validate).value_or(AXON_INTERNAL);
    }
};

std::string quote(std::string_view text) {
    std::string result{"\""};
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') result += '\\';
        if (c < 32) {
            result += "\\u00";
            result += hex[c >> 4];
            result += hex[c & 15];
        } else result += char(c);
    }
    return result + '"';
}

void samples(std::ostream& out, const benchmark::Samples& s) {
    out << R"({"base_median_ns":)" << s.base_median_ns << R"(,"base_p95_ns":)" << s.base_p95_ns
        << R"(,"candidate_median_ns":)" << s.candidate_median_ns
        << R"(,"candidate_p95_ns":)" << s.candidate_p95_ns << R"(,"wins":)" << s.wins
        << R"(,"pairs":)" << s.pairs << "}";
}

struct Preparation {
    NumericAlignment alignment;
    std::array<std::shared_ptr<Operation>,4> ops;
    std::array<std::string,4> reasons;
    detail::NumericCalibration results;
    detail::NumericCalibration kernels;
    detail::KernelTrials trials;
    std::array<U, 4> setup{};
    std::array<U, 4> fingerprint_ns{};
    using Clock = std::chrono::steady_clock;
    const Clock::time_point started = Clock::now();
    static U elapsed(Clock::time_point when) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - when).count();
    }
    std::string reason;

    std::string report(const NumericOptions& o, const RuntimeOptions& options) const {
        const auto required = detail::numeric_calibration_bytes(o, alignment);
        const auto cap = options.calibration_budget_bytes;
        const auto& bound = ops[results.selected]->bound;
        const auto id = results.selected;
        const auto comparison = std::max(internal_kernel, kernels.selected);
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << R"({"provider":)" << quote(names[id]) << R"(,"reason":)" << quote(reason)
            << R"(,"op":)" << quote(operations[o.op]) << R"(,"precision":)" << o.precision
            << R"(,"m":)" << o.m << R"(,"n":)" << o.n << R"(,"k":)" << o.k
            << R"(,"lda":)" << o.lda << R"(,"ldb":)" << o.ldb << R"(,"inplace":)" << o.inplace
            << R"(,"alignment_mod64":[)" << alignment.a << ',' << alignment.b << ',' << alignment.out << ']'
            << R"(,"kernel":)" << quote(ops[id]->kernel_name())
            << R"(,"fused":)" << (id != AXON_NUMERIC_AXON ? "null" : bound.fused ? "true" : "false")
            << R"(,"permutation":)" << quote(id == AXON_NUMERIC_AXON ? bound.permutation : "external")
            << R"(,"prepare_ns":)" << elapsed(started)
            << R"(,"expected_calls":)" << options.expected_calls
            << R"(,"calibration_required_bytes":)" << required
            << R"(,"calibration_budget_bytes":)" << cap
            << R"(,"shortfall_bytes":)" << (required > cap ? required - cap : 0)
            << R"(,"kernel_cache":)" << quote(caches[static_cast<unsigned>(kernels.cache)])
            << R"(,"kernel_comparison":)" << quote(kernels.skipped.empty() ? kernels.reasons[comparison] : kernels.skipped)
            << R"(,"kernel_compute":)";
        samples(out, kernels.compute[comparison]);
        out << R"(,"kernel_dispatch":)";
        samples(out, kernels.dispatch[comparison]);
        if (trials.count) {
            out << R"(,"kernel_challenger":)" << quote(trials.entries[comparison - internal_kernel].name)
                << R"(,"kernel_trials":{)";
            for (unsigned i = 0; i < trials.count; ++i) {
                if (i) out << ',';
                const auto slot = internal_kernel + i;
                out << quote(trials.entries[i].name) << R"(:{"reason":)"
                    << quote(kernels.skipped.empty() ? kernels.reasons[slot] : kernels.skipped)
                    << R"(,"compute":)";
                samples(out, kernels.compute[slot]);
                out << R"(,"dispatch":)";
                samples(out, kernels.dispatch[slot]);
                out << '}';
            }
            out << '}';
        }
        out
            << R"(,"cache":)" << quote(caches[static_cast<unsigned>(results.cache)])
            << R"(,"calibration_peak_bytes":)" << std::max(kernels.peak_bytes, results.peak_bytes)
            << R"(,"table_bytes":)" << (ops[id]->table ? o.n * (o.precision / 8) : 0)
            << R"(,"vendor_threads":)" << o.vendor_threads
            << R"(,"slots":)" << o.slots << R"(,"candidates":{)";
        for (unsigned i = 1; i <= 3; ++i) {
            if (i > 1) out << ',';
            const auto& why = results.reasons[i].empty() ? reasons[i] : results.reasons[i];
            const auto* mod = ops[i] ? &ops[i]->module : nullptr;
            out << quote(names[i]) << R"(:{"reason":)" << quote(why)
                << R"(,"prepare_ns":)" << setup[i]
                << R"(,"fingerprint_ns":)" << fingerprint_ns[i]
                << R"(,"path":)" << quote(mod ? mod->path : "")
                << R"(,"library":)" << quote(mod ? mod->library : "")
                << R"(,"binary_bytes":)" << (mod ? mod->binary_bytes : 0)
                << R"(,"version":)" << quote(i == 1 ? axon_math_build_id() : mod ? mod->version : "")
                << R"(,"compute":)";
            samples(out, results.compute[i]);
            out << R"(,"dispatch":)";
            samples(out, results.dispatch[i]);
            out << '}';
        }
        return out.str() + "}}";
    }

    void prepare(const RuntimeOptions& options, const RuntimePlan& plan, NumericOptions& o,
                 detail::NumericFiles* files) {
        if (o.struct_size != sizeof(o) || o.abi_version != 1)
            throw NumericError(AXON_BAD_ABI, "invalid numeric ABI");
        if (o.op < AXON_NUMERIC_MATMUL || o.op > AXON_NUMERIC_IRFFT ||
            (o.precision != 32 && o.precision != 64) || o.provider > AXON_NUMERIC_ONEMKL ||
            !o.vendor_threads || o.vendor_threads > INT_MAX ||
            (o.vendor_threads > 1 && (o.provider != AXON_NUMERIC_ONEMKL || o.op != AXON_NUMERIC_MATMUL)) ||
            o.slots > 64 || o.inplace > 1 || o.axon_only > 1 ||
            (o.provider >= AXON_NUMERIC_OPENBLAS && (o.kernel || o.axon_only)) ||
            (o.provider == AXON_NUMERIC_OPENBLAS && o.op != AXON_NUMERIC_MATMUL))
            throw NumericError(AXON_BAD_LAYOUT, "invalid numeric options");
        if (!o.slots) o.slots = 1;
        o.precision == 32 ? normalize<float>(o) : normalize<double>(o);
        if (!detail::valid_alignment(o, alignment))
            throw NumericError(AXON_BAD_LAYOUT, "invalid numeric alignment");
        const auto bound = detail::bind_numeric_kernel(o);
        if (!bound.run)
            throw NumericError(AXON_NUMERIC_UNAVAILABLE, "AXON kernel unavailable");
        const bool strict = options.pool_policy == PoolPolicy::required || o.axon_only;
        // Validate spans too. Individual dimensions can fit LP64 while
        // linear offsets into a padded matrix exceed its 32-bit range.
        const detail::NumericExtents extents(o);
        const bool lp64 = o.op == AXON_NUMERIC_MATMUL ?
            std::max<U>({o.lda, o.ldb, extents.out, extents.a, extents.b}) <= INT_MAX : 2 * o.n <= INT_MAX;
        if (strict && o.provider >= AXON_NUMERIC_OPENBLAS)
            throw NumericError(AXON_NUMERIC_UNAVAILABLE, "vendor incompatible with required pool");
        if (o.vendor_threads > 1 && (!plan.cpu_slots || !plan.execution_cpus.empty() ||
            o.vendor_threads > plan.cpu_limit || o.vendor_threads > plan.hardware.worker_limit()))
            throw NumericError(AXON_NUMERIC_UNAVAILABLE, "vendor threads exceed CPU or placement policy");
        if (strict && o.op != AXON_NUMERIC_MATMUL && !o.twiddles)
            throw NumericError(AXON_BAD_LAYOUT, "caller FFT table required");
        if (!lp64 && o.provider >= AXON_NUMERIC_OPENBLAS)
            throw NumericError(AXON_OVERFLOW, "LP64 dimension overflow");

        const auto& budget = options.managed_budget;
        const bool fits = detail::fits_numeric_budget(options, plan, o, alignment);
        const bool can_restore = !options.retune && !options.cache_directory.empty();
        std::unique_lock<std::mutex> guard;
        if (budget && automatic_trials(options, o))
            guard = std::unique_lock(budget->calibration_mutex());
        auto create = [&] {
            return std::allocate_shared<Operation>(memory::BudgetAllocator<Operation>{budget}, o, budget);
        };
        detail::NumericCandidates candidates{};
        reasons.fill("not_requested");
        if (o.provider <= AXON_NUMERIC_AXON) {
            if (o.op != AXON_NUMERIC_MATMUL && !o.twiddles) {
                const auto bytes = o.n * (o.precision / 8);
                const auto& h = plan.hardware;
                if ((h.physical_memory && bytes > h.physical_memory) ||
                    (h.memory_limit && bytes > *h.memory_limit))
                    throw NumericError(AXON_NUMERIC_UNAVAILABLE, "FFT table exceeds memory limit");
            }
            auto& own = ops[AXON_NUMERIC_AXON];
            own = create();
            own->bound = bound;
            if (o.precision == 32) own->prepare_axon<float>(budget);
            else own->prepare_axon<double>(budget);
            setup[1] = elapsed(started);
            candidates[1] = {own.get(), Operation::trial, bound.name, 0, setup[1]};
            reasons[1] = "selected";

            // First compare AXON implementations, even without a vendor.
            // All challengers borrow the prepared table without reinitializing it.
            if (options.tune_kernels && automatic_trials(options, o) && (fits || can_restore)) {
                auto baseline = o;
                baseline.kernel = AXON_MATH_KERNEL_BASELINE;
                const auto scalar = detail::bind_numeric_kernel(baseline);
                if (bound.run == scalar.run) {
                    trials = detail::scalar_trials(o);
                } else if (scalar.run) {
                    // Preserve the existing SIMD vs scalar comparison.
                    trials.entries[trials.count++] = scalar;
                }
                if (!trials.count) kernels.skipped = "single_kernel";
                else try {
                    // All implementations share one table and the same setup
                    // cost. Measure every challenger against the original AUTO.
                    auto local = candidates;
                    std::array<std::optional<Operation>, detail::KernelTrials::capacity> operations;
                    for (unsigned i = 0; i < trials.count; ++i) {
                        auto& trial = operations[i].emplace(o, budget);
                        trial.table = own->table;
                        trial.bound = trials.entries[i];
                        local[internal_kernel + i] = {&trial, Operation::trial,
                            std::string("internal/") + trial.bound.name, 0, setup[1]};
                    }
                    kernels = detail::calibrate_numeric(options, plan, o, local, alignment);
                    if (kernels.selected >= internal_kernel) {
                        const auto& selected = trials.entries[kernels.selected - internal_kernel];
                        candidates[1].fingerprint = selected.name;
                        own->bound = selected;
                    }
                } catch (const std::bad_alloc&) { kernels.skipped = "allocation_failed"; }
            } else if (options.tune_kernels && !o.provider && !o.kernel &&
                       options.optimization == Optimization::automatic && !fits) {
                kernels.skipped = "calibration_budget";
            }
        }
        if (o.provider) reason = "explicit";
        else if (strict) reason = "axon_only";
        else if (o.kernel) reason = "explicit_kernel";
        else if (!lp64) reason = "lp64_overflow";
        else if (options.optimization == Optimization::manual) reason = "manual";
        else if (!fits && !can_restore) reason = "calibration_budget";
        else if (benchmark::detail::TrialWindow::expired()) reason = "time_budget";
        else if (options.expected_calls && options.expected_calls < 20) reason = "short_lifetime";
        unsigned eligible = 3;
        // A reduced scratch allowance may replay verified samples. Consult
        // the lightweight index before loading any module in this case.
        if (reason.empty() && (options.cache_only || !fits)) {
            eligible = detail::cached_providers(options, plan, o, candidates[1], alignment);
            if (!eligible) reason = !fits ? "calibration_budget" : "cache_miss";
        }
        if (!o.provider && !reason.empty()) {
            reasons[2] = reasons[3] = reason;
            return;
        }

        for (unsigned id : {AXON_NUMERIC_OPENBLAS, AXON_NUMERIC_ONEMKL}) {
            if (o.provider && o.provider != id) continue;
            if (!(eligible & (1u << (id - 2)))) continue;
            if (!o.provider && benchmark::detail::TrialWindow::expired()) {
                reason = "time_budget";
                return;
            }
            if (id == AXON_NUMERIC_OPENBLAS && o.op != AXON_NUMERIC_MATMUL) {
                reasons[id] = "unsupported_op";
                continue;
            }
            try {
                auto& op = ops[id];
                const auto start = Clock::now();
                op = create();
                auto& module = op->module;
                reasons[id] = module.load(id);
                if (reasons[id].empty() && o.vendor_threads > 1) {
                    if (!module.threaded_matmul) reasons[id] = "threaded_matmul_unavailable";
                }
                if (reasons[id].empty() && o.op != AXON_NUMERIC_MATMUL &&
                    !op->descriptors.prepare(module.api, o)) reasons[id] = "descriptor_failed";
                if (reasons[id].empty()) {
                    auto& c = candidates[id];
                    if (!o.provider && files) {
                        const auto fingerprint_start = Clock::now();
                        c.fingerprint = module.fingerprint(*files);
                        fingerprint_ns[id] = elapsed(fingerprint_start);
                    }
                    c.extra_bytes = module.binary_bytes;
                    c.prepare_ns = setup[id] = elapsed(start);
                    c.context = op.get();
                    c.run = Operation::trial;
                    reasons[id] = o.provider ? "selected" : "available";
                }
            } catch (benchmark::detail::Timeout) {
                reason = reasons[id] = "time_budget";
                return;
            } catch (const std::bad_alloc&) { reasons[id] = "allocation_failed"; }
            if (o.provider && !candidates[id].run)
                throw NumericError(AXON_NUMERIC_UNAVAILABLE, std::string(names[id]) + " " + reasons[id]);
        }
        if (o.provider) {
            results.selected = o.provider;
            return;
        }
        if (!candidates[2].run && !candidates[3].run) {
            reason = "no_compatible_vendor";
            return;
        }
        try {
            results = detail::calibrate_numeric(options, plan, o, candidates, alignment);
            if (results.cache == CacheStatus::written)
                detail::remember_providers(options, plan, o, candidates, alignment);
            reason = !results.skipped.empty() ? results.skipped :
                     results.selected == AXON_NUMERIC_AXON ? "reference_retained" : "measured";
        } catch (const std::bad_alloc&) { reason = "calibration_allocation_failed"; }
    }
};
} // namespace

struct NumericPlan::Impl {
    std::shared_ptr<void> cpu_lease;
    std::shared_ptr<Operation> operation;
    unsigned provider;
    std::size_t calibration_bytes;
    memory::Reservation report_charge;
    std::string report;

    Impl(const RuntimeOptions& options, const RuntimePlan& plan, NumericOptions o,
         detail::NumericFiles* files, NumericAlignment alignment) : cpu_lease(plan.cpu_lease) {
        benchmark::detail::TrialWindow window(options.prepare_budget_us);
        Preparation state;
        state.alignment = alignment;
        state.prepare(options, plan, o, files);
        calibration_bytes = detail::numeric_calibration_bytes(o, alignment);
        provider = state.results.selected;
        auto text = state.report(o, options);
        operation = std::move(state.ops[provider]);
        operation->cpu_slots = plan.cpu_slots;
        state.ops = {}; // discard nonselected metadata before committing the report
        if (options.managed_budget)
            report_charge = options.managed_budget->reserve(text.capacity() + 1);
        report = std::move(text);
    }
};

NumericPlan::NumericPlan(const RuntimeOptions& options, const RuntimePlan& plan, NumericOptions shape,
                         detail::NumericFiles* files, NumericAlignment alignment)
    : impl_(std::allocate_shared<Impl>(memory::BudgetAllocator<Impl>{options.managed_budget},
                                       options, plan, shape, files, alignment)) {}

NumericPlan Runtime::prepare_numeric(NumericOptions options) const {
    return prepare_numeric(options, {});
}

NumericPlan Runtime::prepare_numeric(NumericOptions options, NumericAlignment alignment) const {
    return prepare_numeric(options, alignment, options_.expected_calls);
}

NumericPlan Runtime::prepare_numeric(NumericOptions options, NumericAlignment alignment,
                                    std::uint64_t expected_calls) const {
    const auto& p = plan();
    std::optional<RuntimeOptions> adjusted;
    if (expected_calls != options_.expected_calls) {
        adjusted.emplace(options_);
        adjusted->expected_calls = expected_calls;
    }
    const auto& settings = adjusted ? *adjusted : options_;
    // Both vendor and AXON-only trials must use this preparing thread's CPU
    // set, even when the runtime was initialized before an affinity change.
    if (automatic_trials(settings, options) || options.vendor_threads > 1) {
        auto current = hardware::detect();
        if (!detail::same_numeric_hardware(current, p.hardware)) {
            auto snapshot = p;
            snapshot.hardware = std::move(current);
            return NumericPlan(settings, snapshot, options, numeric_files_.get(), alignment);
        }
    }
    return NumericPlan(settings, p, options, numeric_files_.get(), alignment);
}

template<math::Real T>
NumericPlan Runtime::prepare_matmul(math::MatrixView<T> a, math::MatrixView<T> b,
                                    std::type_identity_t<std::span<T>> out) const {
    if (a.cols != b.rows) throw NumericError(AXON_BAD_LAYOUT, "matrix inner dimensions differ");
    check(detail::validation::product(a.rows, b.cols, a.cols, a.data.data(), a.data.size(), a.stride,
                                      b.data.data(), b.data.size(), b.stride, out.data(), out.size()),
          "invalid matrix buffers");
    auto shape = numeric_options(AXON_NUMERIC_MATMUL, 8 * sizeof(T), b.cols);
    shape.m = a.rows;
    shape.k = a.cols;
    shape.lda = a.stride;
    shape.ldb = b.stride;
    auto offset = [](const T* p) { return unsigned(reinterpret_cast<std::uintptr_t>(p) % 64); };
    return prepare_numeric(shape, {offset(a.data.data()), offset(b.data.data()), offset(out.data())});
}
template NumericPlan Runtime::prepare_matmul<float>(math::MatrixView<float>, math::MatrixView<float>,
                                                    std::span<float>) const;
template NumericPlan Runtime::prepare_matmul<double>(math::MatrixView<double>, math::MatrixView<double>,
                                                     std::span<double>) const;

bool NumericPlan::belongs_to(const RuntimePlan& plan) const noexcept {
    return impl_ && impl_->operation->cpu_slots == plan.cpu_slots;
}
std::string NumericPlan::batch_fingerprint(detail::NumericFiles& files) const {
    const auto& op = *impl_->operation;
    return op.module.api ? op.module.fingerprint(files) : std::string(op.bound.name);
}
std::uint32_t NumericPlan::provider() const noexcept { return impl_->provider; }
const char* NumericPlan::kernel_name() const noexcept { return impl_->operation->kernel_name(); }
const NumericOptions& NumericPlan::options() const noexcept { return impl_->operation->o; }
const std::string& NumericPlan::module_path() const noexcept { return impl_->operation->module.path; }
const std::string& NumericPlan::library_path() const noexcept { return impl_->operation->module.library; }
const std::string& NumericPlan::diagnostics() const noexcept { return impl_->report; }
NumericRequirements NumericPlan::requirements() const noexcept {
    const auto& op = *impl_->operation;
    const auto unit = op.o.precision / 8;
    return {op.counts.a, op.counts.b, op.counts.out, op.counts.out * unit,
            0, impl_->calibration_bytes, op.table ? std::size_t(op.o.n) * unit : 0};
}
int NumericPlan::validate(const void* a, U ac, const void* b, U bc, void* out, U oc) const noexcept {
    return impl_->operation->validate(a, ac, b, bc, out, oc);
}
int NumericPlan::execute(const void* a, U ac, const void* b, U bc, void* out, U oc) const noexcept {
    return impl_->operation->execute(a, ac, b, bc, out, oc, true).value_or(AXON_NUMERIC_BUSY);
}
std::optional<int> NumericPlan::try_execute(const void* a, U ac, const void* b, U bc,
                                            void* out, U oc) const noexcept {
    return impl_->operation->execute(a, ac, b, bc, out, oc, true, false);
}
} // namespace axon
