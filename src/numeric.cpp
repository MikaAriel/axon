#include <axon/runtime.hpp>
#include "numeric_calibration.hpp"
#include "numeric_module.hpp"
#include "numeric_panels.hpp"
#include "numeric_workspace.hpp"
#include "paired.hpp"

#include <algorithm>
#include <atomic>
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
namespace detail {
TuningDecision tuning_decision(const TuningCosts& cost, std::uint64_t calls, bool device,
                               std::uint64_t budget_us) {
    if (cost.baseline_ns == 0 || cost.candidate_ns == 0)
        throw NumericError(AXON_BAD_LAYOUT, "per-call tuning estimates must be positive");
    TuningDecision result;
    if (!calls || !cost.baseline_ns || !cost.candidate_ns || !cost.fixed_ns ||
        (device && !cost.transfer_ns)) {
        result.skipped = "cost_unknown";
        return result;
    }
    const auto base = *cost.baseline_ns, fixed = *cost.fixed_ns;
    result.skipped = "cost_unprofitable";
    std::uint64_t extra, total;
    if (__builtin_add_overflow(*cost.candidate_ns, cost.transfer_ns.value_or(0), &extra) ||
        __builtin_add_overflow(extra, cost.repack_ns, &extra)) return result;
    if (extra >= base) {
        if (!__builtin_mul_overflow(calls, extra - base, &total) &&
            !__builtin_add_overflow(total, fixed, &total) && total <= INT64_MAX)
            result.estimated_net_ns = -static_cast<std::int64_t>(total);
        return result;
    }

    // Decide exactly even on 32-bit targets, without overflowing calls * saving.
    const auto saving = base - extra, threshold = fixed / saving;
    if (threshold < UINT64_MAX) result.break_even_calls = threshold + 1;
    if (calls > threshold) {
        result.skipped = budget_us && (fixed / 1000 + (fixed % 1000 != 0)) > budget_us
                       ? "cost_budget" : nullptr;
        // Subtract the fixed cost before forming a potentially huge product.
        if (!__builtin_mul_overflow(calls - threshold - 1, saving, &total) &&
            !__builtin_add_overflow(total, saving - fixed % saving, &total) && total <= INT64_MAX)
            result.estimated_net_ns = static_cast<std::int64_t>(total);
    } else {
        const auto loss = fixed - calls * saving;
        if (loss <= INT64_MAX) result.estimated_net_ns = -static_cast<std::int64_t>(loss);
    }
    return result;
}

void TuningDecision::report(std::ostream& out) const {
    out << R"(,"tuning_decision":")" << (skipped ? skipped : "eligible") << '"'
        << R"(,"estimated_net_ns":)";
    if (estimated_net_ns) out << *estimated_net_ns;
    else out << "null";
    out << R"(,"break_even_calls":)";
    if (break_even_calls) out << *break_even_calls;
    else out << "null";
}
} // namespace detail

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

// A cold, repeated dense product should not need a synthetic copy of A, B,
// C and the reference just to reach an installed BLAS. Keep constrained
// runtimes and requests for calibration on their existing paths.
bool prefer_dense_blas(const RuntimeOptions& options, const RuntimePlan& plan,
                       const NumericOptions& o, bool fits) {
    const auto& hw = plan.hardware;
    return o.op == AXON_NUMERIC_MATMUL && !o.provider && !o.kernel && !o.axon_only &&
           o.m >= 256 && o.n >= 256 && o.k >= 256 && o.lda == o.k && o.ldb == o.n &&
           hw.avx2 && hw.fma && options.expected_calls >= 20 &&
           options.optimization == Optimization::automatic && options.profile == Profile::balanced &&
           options.pool_policy != PoolPolicy::required && !options.realtime && !options.managed_budget &&
           !options.cache_only && options.cache_directory.empty() && !options.prepare_budget_us &&
           options.calibration_budget_bytes == RuntimeOptions{}.calibration_budget_bytes &&
           (!fits || (!options.tune_kernels && !options.retune));
}

bool is_real(const NumericOptions& o) { return o.op >= AXON_NUMERIC_RFFT; }
bool inverse(const NumericOptions& o) {
    return o.op == AXON_NUMERIC_IFFT || o.op == AXON_NUMERIC_IRFFT;
}

void check(int status, const char* message) {
    if (status) throw NumericError(status, message);
}

void validate_numeric_options(const NumericOptions& o) {
    if (o.struct_size != sizeof(o) || o.abi_version != 1)
        throw NumericError(AXON_BAD_ABI, "invalid numeric ABI");
    if (o.op < AXON_NUMERIC_MATMUL || o.op > AXON_NUMERIC_IRFFT)
        throw NumericError(AXON_BAD_LAYOUT, "unknown numeric operation");
    if (o.precision != 32 && o.precision != 64)
        throw NumericError(AXON_BAD_LAYOUT, "precision must be 32 or 64");
    if (o.slots > 64)
        throw NumericError(AXON_BAD_LAYOUT, "slots must be 0..64 (0 selects one slot)");
    if (o.inplace > 1 || o.axon_only > 1)
        throw NumericError(AXON_BAD_LAYOUT, "inplace and axon_only must be 0 or 1");

    if (o.provider > AXON_NUMERIC_ONEMKL)
        throw NumericError(AXON_BAD_LAYOUT, "unknown numeric provider");
    if (!o.vendor_threads || o.vendor_threads > INT_MAX)
        throw NumericError(AXON_BAD_LAYOUT, "vendor_threads must be 1..INT_MAX");
    if (o.vendor_threads > 1 && (o.provider != AXON_NUMERIC_ONEMKL || o.op != AXON_NUMERIC_MATMUL))
        throw NumericError(AXON_BAD_LAYOUT, "vendor_threads > 1 requires explicit oneMKL matmul");
    if (o.provider >= AXON_NUMERIC_OPENBLAS && (o.kernel || o.axon_only))
        throw NumericError(AXON_BAD_LAYOUT, "external providers cannot use kernel or axon_only");
    if (o.provider == AXON_NUMERIC_OPENBLAS && o.op != AXON_NUMERIC_MATMUL)
        throw NumericError(AXON_BAD_LAYOUT, "OpenBLAS requires matmul");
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
    detail::PanelLayout panel{};
    std::shared_ptr<detail::NumericStorage> stripe;
    // Two copies of a plan may execute simultaneously. A contended caller
    // runs the same tiles directly, without waiting for the packing buffer.
    mutable std::atomic_flag packing{};

    void multiply(const void* a, const void* b, void* out) const noexcept {
        if (!panel.width) return bound.run(o, nullptr, a, b, out);
        if (!stripe) return bound.run(o, &panel, a, b, out);
        if (!packing.test_and_set(std::memory_order_acquire)) {
            bound.run(o, &panel, a, b, out);
            packing.clear(std::memory_order_release);
        } else {
            auto direct = panel;
            direct.mode = detail::PanelMode::direct;
            direct.buffer = nullptr;
            bound.run(o, &direct, a, b, out);
        }
    }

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
                multiply(a, b, out);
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
    const char* wide_status = "not_requested";
    std::array<U, 4> setup{};
    std::array<U, 4> fingerprint_ns{};
    using Clock = std::chrono::steady_clock;
    const Clock::time_point started = Clock::now();
    static U elapsed(Clock::time_point when) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - when).count();
    }
    std::string reason;
    const detail::TuningDecision* cost{};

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
            << R"(,"avx512_candidates":)" << quote(wide_status)
            << R"(,"kernel_cache":)" << quote(caches[static_cast<unsigned>(kernels.cache)])
            << R"(,"kernel_comparison":)" << quote(kernels.skipped.empty() ? kernels.reasons[comparison] : kernels.skipped)
            << R"(,"kernel_compute":)";
        samples(out, kernels.compute[comparison]);
        out << R"(,"kernel_dispatch":)";
        samples(out, kernels.dispatch[comparison]);
        if (cost) cost->report(out);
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
            << R"(,"panel_width":)" << ops[id]->panel.width
            << R"(,"panel_depth":)" << ops[id]->panel.depth
            << R"(,"execution_scratch_bytes":)" << ops[id]->panel.bytes(o)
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
        validate_numeric_options(o);
        if (!o.slots) o.slots = 1;
        o.precision == 32 ? normalize<float>(o) : normalize<double>(o);
        if (!detail::valid_alignment(o, alignment))
            throw NumericError(AXON_BAD_LAYOUT, "invalid numeric alignment");
        auto bound = detail::bind_numeric_kernel(o);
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
        const bool dense = lp64 && !cost && prefer_dense_blas(options, plan, o, fits);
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
            // Keep the default and the calibration baseline distinct. A
            // requested ISA, packed operand or constrained plan is unchanged.
            if (o.provider == AXON_NUMERIC_AXON && o.op == AXON_NUMERIC_MATMUL &&
                !o.kernel && !strict && o.m == 128 && o.n == 128 && o.k == 128 &&
                o.lda == o.k && o.ldb == o.n && options.expected_calls >= 20 &&
                options.optimization == Optimization::automatic && !options.realtime &&
                options.calibration_budget_bytes && !options.cache_only && !options.tune_kernels &&
                plan.hardware.avx2 && plan.hardware.fma) {
                const auto wide = detail::avx512_kernel(o, 8);
                if (wide.run) bound = wide;
                else if (const auto tile = detail::panel_kernel(o, 6, detail::PanelMode::direct); tile.run) {
                    bound = tile;
                    own->panel = detail::panel_layout(o, plan.hardware.l1d_bytes,
                                                      plan.hardware.l2_bytes, detail::PanelMode::direct);
                }
            }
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
                std::array<detail::PanelLayout, detail::KernelTrials::capacity> panels{};
                if (o.op == AXON_NUMERIC_MATMUL) {
                    // GEMV and the wider GEMM tiles are mutually exclusive.
                    if (o.n == 1) {
                        const auto pairs = detail::gemv_pairs_kernel(o);
                        if (pairs.run) trials.entries[trials.count++] = pairs;
                    }
                    // Compare the 4-row tile at equal blocking with AVX2,
                    // then add taller candidates only if a full tile fits.
                    const auto wide = detail::avx512_kernel(o, 4, &wide_status);
                    if (wide.run) {
                        trials.entries[trials.count++] = wide;
                        for (unsigned rows : {6, 8}) {
                            if (o.m < rows) break;
                            const auto extra = detail::avx512_kernel(o, rows);
                            if (extra.run) trials.entries[trials.count++] = extra;
                        }
                    }
                }
                if (o.op == AXON_NUMERIC_MATMUL && bound.run != scalar.run && o.m >= 6 && o.n >= 16 && o.k >= 16) {
                    const auto& hw = plan.hardware;
                    auto add = [&](unsigned rows, detail::PanelMode mode) {
                        if (trials.count == trials.entries.size()) return;
                        auto spec = detail::panel_layout(o, hw.l1d_bytes, hw.l2_bytes, mode);
                        if (mode == detail::PanelMode::live) {
                            const auto bytes = spec.bytes(o);
                            const auto base = detail::numeric_calibration_bytes(o, alignment);
                            if (strict || !fits || bytes > options.calibration_budget_bytes - base ||
                                (hw.physical_memory && bytes > hw.physical_memory - base) ||
                                (hw.memory_limit && bytes > *hw.memory_limit - base)) return;
                        }
                        auto kernel = detail::panel_kernel(o, rows, mode);
                        if (!kernel.run) return;
                        panels[trials.count] = spec;
                        trials.entries[trials.count++] = kernel;
                    };
                    add(4, detail::PanelMode::direct);
                    add(6, detail::PanelMode::direct);
                    add(4, detail::PanelMode::live);
                }
                if (!trials.count) kernels.skipped = "single_kernel";
                else try {
                    // Include the extra setup and copy cost for packed B.
                    // Other trials share the original table and setup cost.
                    auto local = candidates;
                    std::array<std::optional<Operation>, detail::KernelTrials::capacity> operations;
                    auto reserve_stripe = [&](Operation& trial, std::size_t bytes) {
                        trial.stripe = std::allocate_shared<detail::NumericStorage>(
                            memory::BudgetAllocator<detail::NumericStorage>{budget}, bytes, budget);
                        trial.panel.buffer = trial.stripe->data();
                    };
                    for (unsigned i = 0; i < trials.count; ++i) {
                        auto& trial = operations[i].emplace(o, budget);
                        trial.table = own->table;
                        trial.bound = trials.entries[i];
                        trial.panel = panels[i];
                        const auto bytes = trial.panel.bytes(o);
                        const auto start = Clock::now();
                        if (bytes && !options.cache_only) reserve_stripe(trial, bytes);
                        local[internal_kernel + i] = {&trial, Operation::trial,
                            std::string("internal/") + trial.bound.name, bytes,
                            setup[1] + (bytes && !options.cache_only ? elapsed(start) : 0)};
                    }
                    kernels = detail::calibrate_numeric(options, plan, o, local, alignment);
                    // A cache-only lookup never executes a candidate. Rank the
                    // identical candidate set with a lower bound of zero extra
                    // allocation cost. A scratch candidate losing even at that
                    // bound cannot win after adding its real cost. Allocate
                    // only a potential winner, then re-rank the same samples.
                    while (options.cache_only && kernels.cache == CacheStatus::hit &&
                           kernels.selected >= internal_kernel) {
                        auto& selected = *operations[kernels.selected - internal_kernel];
                        auto& candidate = local[kernels.selected];
                        if (!candidate.extra_bytes || selected.stripe) break;
                        const auto start = Clock::now();
                        reserve_stripe(selected, candidate.extra_bytes);
                        candidate.prepare_ns = setup[1] + elapsed(start);
                        detail::rerank_cached_numeric(kernels, local, options);
                    }
                    if (kernels.peak_bytes)
                        for (const auto& panel : panels) kernels.peak_bytes += panel.bytes(o);
                    if (kernels.selected >= internal_kernel) {
                        auto& selected = *operations[kernels.selected - internal_kernel];
                        candidates[1].fingerprint = selected.bound.name;
                        candidates[1].extra_bytes = selected.panel.bytes(o);
                        candidates[1].prepare_ns = local[kernels.selected].prepare_ns;
                        own->bound = selected.bound;
                        own->panel = selected.panel;
                        own->stripe = std::move(selected.stripe);
                    }
                } catch (const std::bad_alloc&) {
                    // A deferred allocation can fail after restoring a record.
                    // Report the safe original kernel, not an uncommitted winner.
                    kernels = {};
                    kernels.skipped = "allocation_failed";
                }
            } else if (options.tune_kernels && !o.provider && !o.kernel &&
                       options.optimization == Optimization::automatic && !fits) {
                kernels.skipped = "calibration_budget";
            }
        }
        if (cost && cost->skipped && options.tune_kernels &&
            (options.optimization == Optimization::manual || kernels.skipped == "cache_miss"))
            kernels.skipped = cost->skipped;
        if (o.provider) reason = "explicit";
        else if (strict) reason = "axon_only";
        else if (o.kernel) reason = "explicit_kernel";
        else if (!lp64) reason = "lp64_overflow";
        else if (options.optimization == Optimization::manual)
            reason = cost && cost->skipped ? cost->skipped : "manual";
        else if (!fits && !can_restore && !dense) reason = "calibration_budget";
        else if (benchmark::detail::TrialWindow::expired()) reason = "time_budget";
        else if (options.expected_calls && options.expected_calls < 20) reason = "short_lifetime";
        unsigned eligible = 3;
        // A reduced scratch allowance may replay verified samples. Consult
        // the lightweight index before loading any module in this case.
        if (reason.empty() && !dense && (options.cache_only || !fits)) {
            bool cold = true;
            if (files) {
                std::lock_guard lock(files->mutex);
                cold = files->hashes.empty();
            }
            const auto hint = detail::cached_providers(options, plan, o, candidates[1], alignment, cold);
            for (unsigned i : {2u, 3u})
                if (hint.cost_mask & (1u << (i - 2))) reasons[i] = "verification_cost";
            if (hint.retain_axon) {
                // The index can keep the already bound reference. Do not
                // report timings for modules we did not load and verify.
                results.cache = CacheStatus::hit;
                reason = "cached_reference";
                return;
            }
            eligible = hint.mask;
            if (!eligible) reason = !fits ? "calibration_budget" :
                cost && cost->skipped ? cost->skipped : "cache_miss";
        }
        if (!o.provider && !reason.empty()) {
            reasons[2] = reasons[3] = reason;
            return;
        }

        std::array order{AXON_NUMERIC_OPENBLAS, AXON_NUMERIC_ONEMKL};
        if (dense && plan.hardware.avx512f) std::swap(order[0], order[1]);
        for (unsigned id : order) {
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
                    if (!o.provider && !dense && files) {
                        const auto fingerprint_start = Clock::now();
                        c.fingerprint = module.fingerprint(*files);
                        c.fingerprint_ns = fingerprint_ns[id] = elapsed(fingerprint_start);
                    }
                    c.extra_bytes = module.binary_bytes;
                    c.prepare_ns = setup[id] = elapsed(start);
                    c.context = op.get();
                    c.run = Operation::trial;
                    reasons[id] = o.provider ? "selected" : "available";
                    if (dense) {
                        results.selected = id;
                        reasons[1] = "fallback";
                        reasons[id] = "selected";
                        reason = "dense_blas";
                        return;
                    }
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
            if (results.peak_bytes) results.peak_bytes += candidates[1].extra_bytes;
            if (results.cache == CacheStatus::written)
                detail::remember_providers(options, plan, o, candidates, results, alignment);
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
         detail::NumericFiles* files, NumericAlignment alignment, NumericSelection* selection,
         const detail::TuningDecision* cost) : cpu_lease(plan.cpu_lease) {
        benchmark::detail::TrialWindow window(options.prepare_budget_us);
        Preparation state;
        state.alignment = alignment;
        state.cost = cost;
        state.prepare(options, plan, o, files);
        if (selection) {
            // Never let a denied allocation, a transient load failure, or a
            // missing disk entry turn into a permanent in-memory decision.
            const auto& why = state.reason;
            selection->reusable = why == "explicit" || why == "measured" || why == "reference_retained" ||
                                  why == "cached_reference" || why == "dense_blas" ||
                                  why == "no_compatible_vendor" || why == "short_lifetime";
            for (unsigned id : {AXON_NUMERIC_OPENBLAS, AXON_NUMERIC_ONEMKL}) {
                const auto& r = state.reasons[id];
                if (r != "not_requested" && r != "verification_cost" && r != "not_built" && r != "available" &&
                    r != "selected" && r != "unsupported_op" && r != "short_lifetime")
                    selection->reusable = false;
                if (state.ops[id]) state.ops[id]->module.dependencies(selection->dependencies);
            }
            if (!state.kernels.skipped.empty() && state.kernels.skipped != "single_kernel" &&
                state.kernels.skipped != "short_lifetime")
                selection->reusable = false;
        }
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
                         detail::NumericFiles* files, NumericAlignment alignment, NumericSelection* selection,
                         const detail::TuningDecision* cost)
    : impl_(std::allocate_shared<Impl>(memory::BudgetAllocator<Impl>{options.managed_budget},
                                       options, plan, shape, files, alignment, selection, cost)) {}

NumericPlan Runtime::prepare_numeric(NumericOptions options) const {
    return prepare_numeric(options, {});
}

NumericPlan Runtime::prepare_numeric(NumericOptions options, NumericAlignment alignment) const {
    return prepare_numeric(options, alignment, options_.expected_calls);
}

NumericPlan Runtime::prepare_numeric(NumericOptions options, NumericAlignment alignment,
                                    std::uint64_t expected_calls) const {
    return prepare_numeric(options, alignment, expected_calls, nullptr);
}

NumericPlan Runtime::prepare_numeric(NumericOptions options, NumericAlignment alignment,
                                    std::uint64_t expected_calls, NumericSelection* selection) const {
    return prepare_numeric_impl(options, alignment, expected_calls, selection, nullptr);
}

NumericPlan Runtime::prepare_numeric(NumericOptions options, NumericAlignment alignment,
                                    std::uint64_t expected_calls, const TuningCosts& costs,
                                    NumericSelection* selection) const {
    return prepare_numeric_impl(options, alignment, expected_calls, selection, &costs);
}

NumericPlan Runtime::prepare_numeric_impl(NumericOptions options, NumericAlignment alignment,
                                         std::uint64_t expected_calls, NumericSelection* selection,
                                         const TuningCosts* costs) const {
    if (selection) *selection = {};
    const auto& p = plan();
    std::optional<RuntimeOptions> adjusted;
    std::optional<detail::TuningDecision> decision;
    if (costs && !options_.cache_only && !options_.realtime && automatic_trials(options_, options))
        decision = detail::tuning_decision(*costs, expected_calls, false, options_.prepare_budget_us);
    const auto* cost = decision ? &*decision : nullptr;
    if (expected_calls != options_.expected_calls || (cost && cost->skipped)) {
        adjusted.emplace(options_);
        adjusted->expected_calls = expected_calls;
        if (cost && cost->skipped) {
            // Preserve verified disk hits without issuing any new trial on a miss.
            if (!options_.retune && !options_.cache_directory.empty()) adjusted->cache_only = true;
            else adjusted->optimization = Optimization::manual;
        }
    }
    const auto& settings = adjusted ? *adjusted : options_;
    // Both vendor and AXON-only trials must use this preparing thread's CPU
    // set, even when the runtime was initialized before an affinity change.
    if (automatic_trials(settings, options) || options.vendor_threads > 1) {
        auto current = hardware::detect();
        if (!detail::same_numeric_hardware(current, p.hardware)) {
            auto snapshot = p;
            snapshot.hardware = std::move(current);
            return NumericPlan(settings, snapshot, options, numeric_files_.get(), alignment, selection, cost);
        }
    }
    return NumericPlan(settings, p, options, numeric_files_.get(), alignment, selection, cost);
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
            op.panel.bytes(op.o), impl_->calibration_bytes, op.table ? std::size_t(op.o.n) * unit : 0};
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
