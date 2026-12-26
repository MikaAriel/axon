#include "runtime_detail.hpp"
#include "hardware_detail.hpp"
#include "paired.hpp"
#include "tbb_backend.hpp"
#include "placement.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <poll.h>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <sys/inotify.h>
#include <unistd.h>
#include <utility>

namespace axon {
namespace {
using math::Kernel;
using Value = std::int64_t;
using Clock = std::chrono::steady_clock;
constexpr auto width = sizeof(Value);

bool same(const MathShape& a, const MathShape& b) noexcept {
    return a.rows == b.rows && a.cols == b.cols && a.col_stride_bytes == b.col_stride_bytes &&
           a.row_stride_bytes == b.row_stride_bytes && a.seeded == b.seeded && a.batch == b.batch;
}

MathShape shape_of(const axon_i64_view_v1& v, bool seeded, unsigned batch = 1) noexcept {
    return {v.rows, v.cols, v.row_stride_bytes, v.col_stride_bytes, seeded, batch};
}

const ShapePlan* find(const RuntimePlan& p, const MathShape& s) noexcept {
    for (std::size_t i = 0; i < p.shape_count; ++i)
        if (same(p.shapes[i].shape, s)) return &p.shapes[i];
    return nullptr;
}

std::size_t multiply(std::uint64_t a, std::uint64_t b) {
    if (a && b > PTRDIFF_MAX / a) throw std::invalid_argument("shape product overflow");
    return static_cast<std::size_t>(a * b);
}

std::size_t add(std::size_t a, std::size_t b) {
    if (b > PTRDIFF_MAX - a) throw std::invalid_argument("shape sum overflow");
    return a + b;
}

// Use the exact accessible extent, including row gaps but no final padding.
std::size_t span_bytes(const MathShape& s) {
    if (!s.batch || s.seeded > 1 || !s.rows || !s.cols ||
        !s.row_stride_bytes || !s.col_stride_bytes ||
        s.row_stride_bytes % width || s.col_stride_bytes % width)
        throw std::invalid_argument("invalid shape");
    const auto row = add(multiply(s.cols - 1, s.col_stride_bytes), width);
    if (row > s.row_stride_bytes) throw std::invalid_argument("overlapping rows");
    return add(multiply(s.rows - 1, s.row_stride_bytes), row);
}

std::size_t workspace(const MathShape& s) {
    const auto buffers = add(span_bytes(s), multiply(multiply(s.cols, s.rows), width * 2));
    const auto seed = s.seeded ? multiply(s.cols, width) : 0;
    return multiply(s.batch, add(buffers, seed));
}

bool overlap(const void* a, std::size_t na, const void* b, std::size_t nb) noexcept {
    const auto left = reinterpret_cast<std::uintptr_t>(a), right = reinterpret_cast<std::uintptr_t>(b);
    return left < right + nb && right < left + na;
}

int preflight(std::span<const MathJob> jobs) noexcept {
    if (jobs.empty()) return AXON_BAD_LAYOUT;
    if (jobs.size() > PTRDIFF_MAX / sizeof(MathJob) || jobs.size() > UINT32_MAX ||
        jobs.size_bytes() > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(jobs.data()))
        return AXON_OVERFLOW;
    for (const auto& j : jobs) {
        const int code = math::validate(&j.input, j.seed, j.seed_count, j.output, j.output_count);
        if (code) return code;
        if (overlap(j.output, j.output_count * width, jobs.data(), jobs.size_bytes())) return AXON_ALIAS;
    }
    // Each individual range is now proven to fit. Inputs may share storage.
    for (const auto& j : jobs) {
        const auto bytes = j.output_count * width;
        for (const auto& k : jobs) {
            if (&j == &k) continue;
            const auto& v = k.input;
            const auto span = (v.rows - 1) * v.row_stride_bytes + (v.cols - 1) * v.col_stride_bytes + width;
            if (overlap(j.output, bytes, k.output, k.output_count * width) ||
                overlap(j.output, bytes, v.data, span) ||
                (k.seed && overlap(j.output, bytes, k.seed, k.seed_count * width))) return AXON_ALIAS;
        }
    }
    return AXON_OK;
}

thread_local bool inside_batch = false;
} // namespace

namespace detail {

class Executor {
    std::vector<int> cpus_;
    void* module_ = nullptr;
    const Backend* api_ = nullptr;
    void* arena_ = nullptr;
    int limits_ = -1;
    std::atomic<bool> stale_{false};
    std::array<std::atomic<std::int64_t>, max_shapes> last_ns_{};
public:
    explicit Executor(const std::vector<int>& cpus) : cpus_(cpus) {}
    Executor(const Executor&) = delete;
    ~Executor() {
        if (limits_ >= 0) close(limits_);
        if (arena_) api_->destroy(arena_);
        if (module_) dlclose(module_);
    }

    const char* open([[maybe_unused]] int cap, [[maybe_unused]] const hardware::Profile& h) {
#ifdef AXON_TBB_MODULE
        Dl_info info{};
        if (!dladdr(reinterpret_cast<void*>(axon_math_build_id_v1), &info) || !info.dli_fname)
            return nullptr;
        // Resolve only beside the loaded math library. No search on PATH.
        const auto dir = std::filesystem::path(info.dli_fname).parent_path();
        if (!dir.is_absolute()) return nullptr;
        // A finished arena can leave scheduler workers and their TLS alive.
        // Keep the module code mapped until process exit, even when the last
        // handle is closed. Arena state itself still belongs to this runtime.
        module_ = dlopen((dir / AXON_TBB_MODULE).c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        if (!module_) return nullptr;
        auto query = reinterpret_cast<Query>(dlsym(module_, "axon_tbb_backend_v1"));
        if (!query || !(api_ = query()) || !(arena_ = api_->create(cap))) return nullptr;
        limits_ = inotify_init1(IN_CLOEXEC | IN_NONBLOCK);
        if (limits_ >= 0) {
            std::ifstream membership("/proc/thread-self/cgroup");
            if (!membership) membership.open("/proc/self/cgroup");
            std::ifstream mounts("/proc/self/mountinfo");
            if (membership && mounts) {
                hardware::Profile current;
                hardware::detail::read_cgroup_limits(current, membership, mounts, limits_);
                if (current.cpu_quota != h.cpu_quota || current.memory_limit != h.memory_limit)
                    stale_.store(true, std::memory_order_relaxed);
            }
        }
        return api_->version;
#else
        return nullptr;
#endif
    }

    bool fresh(const hardware::Profile& h) noexcept {
        if (stale_.load(std::memory_order_relaxed)) return false;
        cpu_set_t mask{};
        pollfd changes{limits_, POLLIN, 0};
        if ((limits_ >= 0 && poll(&changes, 1, 0) != 0) ||
            sched_getaffinity(0, sizeof(mask), &mask) != 0 ||
            static_cast<std::size_t>(CPU_COUNT(&mask)) != h.cpus.size() ||
            !std::ranges::all_of(h.cpus, [&](int id) {
                return id >= 0 && id < CPU_SETSIZE && CPU_ISSET(id, &mask);
            })) {
            stale_.store(true, std::memory_order_relaxed);
            return false;
        }
        return true;
    }
    bool refresh(const hardware::Profile& h) {
        const auto current = hardware::detect();
        if (current.cpu_quota != h.cpu_quota || current.memory_limit != h.memory_limit)
            stale_.store(true, std::memory_order_relaxed);
        return fresh(h);
    }
    static std::int64_t now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count();
    }
    void completed(std::size_t slot) noexcept {
        last_ns_[slot].store(now_ns(), std::memory_order_relaxed);
    }
    bool warm(std::size_t slot) const noexcept {
        const auto previous = last_ns_[slot].load(std::memory_order_relaxed);
        const auto now = now_ns();
        return previous && now >= previous && now - previous < 5'000'000;
    }
    template<class F>
    bool run(unsigned threads, std::size_t n, F& fn) {
        struct Work {
            F& fn;
            std::span<const int> cpus;
            std::atomic<bool> failed{false};
        } work{fn, cpus_};
        // Restrict only the executing pieces, never leave a borrowed TBB
        // thread pinned when returning it to the process-wide scheduler.
        return api_->run(arena_, threads, n, [](void* ctx, std::size_t begin, std::size_t end) noexcept {
            auto& work = *static_cast<Work*>(ctx);
            Placement scope;
            if (!scope.bind(work.cpus)) {
                work.failed.store(true, std::memory_order_relaxed);
                return;
            }
            const auto nested = std::exchange(inside_batch, true);
            for (auto i = begin; i < end; ++i) work.fn(i);
            inside_batch = nested;
            if (!scope.restore()) work.failed.store(true, std::memory_order_relaxed);
        }, &work) && !work.failed.load(std::memory_order_relaxed);
    }
};

Kernel select_kernel(const RuntimePlan& p, const axon_i64_view_v1& v, bool seeded) noexcept {
    const auto* entry = find(p, shape_of(v, seeded));
    return entry ? entry->kernel : p.kernel;
}

std::shared_ptr<Executor> prepare_shapes(const RuntimeOptions& o, RuntimePlan& p) {
    const bool forced = o.backend == Parallel::tbb;
    const bool automatic = o.optimization == Optimization::automatic;
    if (o.backend != Parallel::automatic && o.backend != Parallel::serial && !forced)
        throw std::invalid_argument("unknown parallel backend");
    if (forced && o.pool_policy == PoolPolicy::required)
        throw std::invalid_argument("oneTBB may allocate outside required pools");
    if (o.shapes.size() > max_shapes) throw std::invalid_argument("at most eight math shapes");
    const auto cap = std::min<std::size_t>(p.cpu_limit, INT_MAX);
    // Keep existing defaults. A throughput runtime can opt into wider
    // automatic trials by setting max_threads, bounded to 16 partitions.
    const auto limit = forced && o.max_threads ? cap :
        std::min<std::size_t>(o.profile == Profile::throughput && o.max_threads ? 16 : 4, cap);
    if (forced || (o.backend == Parallel::automatic && automatic && limit > 1 &&
                   o.pool_policy != PoolPolicy::required && o.calibration_budget_bytes)) {
        auto exec = std::make_shared<Executor>(p.execution_cpus);
        if (const auto* version = exec->open(static_cast<int>(limit), p.hardware)) {
            p.tbb_version = version;
            p.thread_limit = limit;
            return exec;
        }
        if (forced) throw std::runtime_error("oneTBB backend unavailable");
    }
    return {};
}

void configure_shapes(const RuntimeOptions& o, RuntimePlan& p) {
    const bool automatic = o.optimization == Optimization::automatic;
    const auto append = [&](const MathShape& s) {
        if (find(p, s)) throw std::invalid_argument("duplicate math shape");
        auto& entry = p.shapes[p.shape_count++];
        entry.shape = s;
        entry.workspace_bytes = workspace(s);
        if (s.batch > 1 && p.thread_limit > 1 && o.backend == Parallel::automatic)
            entry.workspace_bytes = add(entry.workspace_bytes, multiply(s.batch, sizeof(MathJob)));
        entry.candidate = s.col_stride_bytes == 40 ? Kernel::mask :
                          s.col_stride_bytes == width ? p.candidate : Kernel::baseline;
        const auto bytes = entry.workspace_bytes;
        entry.skipped = !automatic || bytes > o.calibration_budget_bytes ||
            (p.hardware.memory_limit && bytes > *p.hardware.memory_limit) ||
            (p.hardware.physical_memory && bytes > p.hardware.physical_memory);
        if (!entry.skipped && (entry.candidate != Kernel::baseline ||
            (s.batch > 1 && p.thread_limit > 1 && o.backend == Parallel::automatic)))
            p.calibration_peak_bytes = std::max(p.calibration_peak_bytes, bytes);
    };
    if (!o.shapes.empty()) {
        for (const auto& s : o.shapes) append(s);
    } else if (automatic) {
        append({8, 3, 24, 8, 0, 1});
        append({8, o.columns, o.columns * 40, 40, 0, 1});
        if (p.thread_limit > 1 && o.backend == Parallel::automatic) {
            append({8, o.columns, o.columns * 8, 8, 0, 8});
            append({32, 256, 2048, 8, 0, 4});
        }
    }
}

} // namespace detail

namespace {
BatchResult dispatch(const RuntimePlan&, detail::Executor*, std::span<const MathJob>, unsigned);

// Reuse exactly one set of input, output, reference and seed buffers across
// distributions and task counts. No matrix materialization in real requests.
class Trial {
    const MathShape shape_;
    const std::size_t span_, count_;
    std::vector<Value> input_, output_, reference_, seeds_;
public:
    explicit Trial(const MathShape& s)
        : shape_(s), span_(span_bytes(s) / width), count_(s.rows * s.cols),
          input_(span_ * s.batch), output_(count_ * s.batch), reference_(output_.size()),
          seeds_(s.seeded ? s.cols * s.batch : 0) {}

    void generate(unsigned pct) {
        std::minstd_rand rng(2123);
        const auto& s = shape_;
        for (std::size_t b = 0; b < s.batch; ++b) {
            for (std::size_t col = 0; col < s.cols; ++col) {
                Value last = 0;
                if (s.seeded) {
                    const Value seed = static_cast<Value>(col % 17) - 5;
                    seeds_[b * s.cols + col] = seed;
                    last = std::max<Value>(0, seed);
                }
                for (std::size_t r = 0; r < s.rows; ++r) {
                    const auto i = b * span_ + (r * s.row_stride_bytes + col * s.col_stride_bytes) / width;
                    const Value x = rng() % 100 < pct ? static_cast<Value>(rng()) + 1 : -1;
                    input_[i] = x;
                    if (x > 0) last = x;
                    reference_[b * count_ + r * s.cols + col] = last;
                }
            }
        }
    }

    benchmark::Samples confirm(const RuntimePlan& plan, detail::Executor* executor, unsigned threads) {
        const auto& s = shape_;
        std::vector<MathJob> jobs(s.batch);
        for (std::size_t i = 0; i < s.batch; ++i) {
            jobs[i] = {{sizeof(axon_i64_view_v1), 1, input_.data() + i * span_, span_ * width,
                        s.rows, s.cols, s.row_stride_bytes, s.col_stride_bytes},
                       s.seeded ? seeds_.data() + i * s.cols : nullptr, s.seeded ? s.cols : 0,
                       output_.data() + i * count_, count_};
        }
        // One request per sample, including all aliases, dispatch and joins.
        // A changed CPU mask invalidates the trial even if serial won by luck.
        bool stale = false;
        const auto result = benchmark::detail::compare(1, [&](bool tuned, unsigned) {
            std::ranges::fill(output_, -1);
            const auto start = Clock::now();
            const auto call = dispatch(plan, executor, jobs, tuned ? threads : 1);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
            if (call.status != AXON_OK || output_ != reference_)
                throw std::runtime_error("incorrect dispatch calibration result");
            if (tuned && call.threads != threads) stale = true;
            return static_cast<std::uint64_t>(ns.count());
        });
        return stale ? benchmark::Samples{} : result;
    }

    benchmark::Samples compare(Kernel base, Kernel candidate, detail::Executor* executor = nullptr,
                               unsigned threads = 1) {
        const auto& s = shape_;
        const auto repeats = std::clamp<std::size_t>(32768 / output_.size(), 1, 128);
        return benchmark::detail::compare(repeats, [&](bool tuned, unsigned) {
            const auto kernel = tuned ? candidate : base;
            std::atomic<bool> failed{false};
            auto one = [&](std::size_t i) noexcept {
                const axon_i64_view_v1 v{sizeof(v), 1, input_.data() + i * span_, span_ * width,
                    s.rows, s.cols, s.row_stride_bytes, s.col_stride_bytes};
                if (math::fill_forward(kernel, &v, s.seeded ? seeds_.data() + i * s.cols : nullptr,
                    s.seeded ? s.cols : 0, output_.data() + i * count_, count_) != AXON_OK)
                    failed.store(true, std::memory_order_relaxed);
            };
            std::ranges::fill(output_, -1);
            const auto start = Clock::now();
            for (std::size_t k = 0; k < repeats; ++k) {
                if (tuned && executor) {
                    if (!executor->run(threads, s.batch, one)) throw std::runtime_error("batch trial failed");
                } else {
                    for (std::size_t b = 0; b < s.batch; ++b) one(b);
                }
            }
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
            if (failed.load(std::memory_order_relaxed) || output_ != reference_)
                throw std::runtime_error("incorrect shape calibration result");
            return static_cast<std::uint64_t>(ns.count());
        });
    }
};

bool reverse_wins(const benchmark::Samples& s, Profile profile) {
    return tuner::faster({s.candidate_median_ns, s.candidate_p95_ns, s.base_median_ns, s.base_p95_ns,
                          s.pairs - s.wins - s.ties, s.pairs, s.ties}, profile);
}
} // namespace

void detail::tune_shapes(const RuntimeOptions& o, RuntimePlan& p, Executor* exec, bool cached) {
    for (std::size_t i = 0; i < p.shape_count; ++i) {
        auto& entry = p.shapes[i];
        const auto& s = entry.shape;
        entry.kernel = s.col_stride_bytes == width ? p.kernel : Kernel::baseline;
        if (o.backend == Parallel::tbb)
            entry.threads = std::min<std::size_t>(p.thread_limit, s.batch);
        if (entry.skipped) continue;

        std::optional<Trial> trial;
        if (entry.candidate != Kernel::baseline) {
            if (!cached) {
                trial.emplace(s);
                for (std::size_t j = 0; j < positive_percent.size(); ++j) {
                    trial->generate(positive_percent[j]);
                    entry.distributions[j] = trial->compare(Kernel::baseline, entry.candidate);
                }
            }
            // Never infer the sign distribution by scanning a real request.
            if (std::ranges::all_of(entry.distributions, [&](const auto& sample) {
                    return tuner::faster(sample, o.profile);
                })) entry.kernel = entry.candidate;
            else if (std::ranges::all_of(entry.distributions, [&](const auto& sample) {
                    return reverse_wins(sample, o.profile);
                })) entry.kernel = Kernel::baseline;
            else entry.kernel = s.col_stride_bytes == width ? math::preferred() : Kernel::baseline;
        }
        if (!exec || s.batch < 2 || o.backend != Parallel::automatic) continue;
        if (!cached) {
            if (!trial) trial.emplace(s);
            trial->generate(85);
        }
        std::uint64_t best = UINT64_MAX;
        for (std::size_t j = 0; j < entry.parallel.size(); ++j) {
            const unsigned n = 2u << j;
            if (n > p.thread_limit || n > s.batch) continue;
            auto& sample = entry.parallel[j];
            if (!cached) sample = trial->compare(entry.kernel, entry.kernel, exec, n);
            if (!tuner::accept_parallel(sample, o.profile)) continue;
            auto& confirmation = entry.dispatch[j];
            if (!cached) confirmation = trial->confirm(p, exec, n);
            if (tuner::accept_parallel(confirmation, o.profile) &&
                confirmation.candidate_median_ns < best) {
                best = confirmation.candidate_median_ns;
                entry.threads = n;
            }
        }
    }
}

ShapePlan Runtime::selection(const MathShape& s) const {
    const auto& p = plan();
    if (const auto* entry = find(p, s)) return *entry;
    (void)span_bytes(s);
    ShapePlan fallback{};
    fallback.shape = s;
    fallback.kernel = s.col_stride_bytes == width ? p.kernel : Kernel::baseline;
    auto single = s;
    single.batch = 1;
    if (const auto* entry = find(p, single)) fallback.kernel = entry->kernel;
    if (options_.backend == Parallel::tbb)
        fallback.threads = std::min<std::size_t>(p.thread_limit, s.batch);
    return fallback;
}

bool Runtime::refresh_limits() const {
    const auto& p = plan();
    return !executor_ || executor_->refresh(p.hardware);
}

std::int32_t Runtime::fill_forward_batch(std::span<const MathJob> jobs) const {
    return run_batch(jobs).status;
}

BatchResult Runtime::run_batch(std::span<const MathJob> jobs) const {
    return dispatch(plan(), executor_.get(), jobs,
                    options_.backend == Parallel::tbb ? static_cast<unsigned>(plan().thread_limit) : 0);
}


BatchResult Runtime::run_numeric_batch(const NumericPlan& operation,
                                        std::span<const NumericJob> jobs) const {
    const auto& p = plan();
    if (jobs.empty() || !operation.belongs_to(p)) return {AXON_BAD_LAYOUT, 0};
    const auto& spec = operation.options();
    if (spec.inplace) return {AXON_BAD_LAYOUT, 0};
    if (jobs.size() > PTRDIFF_MAX / sizeof(NumericJob) ||
        jobs.size_bytes() > UINTPTR_MAX - reinterpret_cast<std::uintptr_t>(jobs.data()))
        return {AXON_OVERFLOW, 0};
    // Validate the entire batch before any write, including descriptors and
    // cross-job input/output overlaps. Read-only inputs can be shared.
    const auto bytes = spec.precision / 8;
    for (const auto& job : jobs) {
        const int code = operation.validate(job.a, job.a_count, job.b, job.b_count,
                                            job.output, job.output_count);
        if (code) return {code, 0};
    }
    const auto req = operation.requirements();
    for (const auto& j : jobs) {
        if (overlap(j.output, req.output_bytes, jobs.data(), jobs.size_bytes())) return {AXON_ALIAS, 0};
        for (const auto& k : jobs) {
            if (&j == &k) continue;
            if (overlap(j.output, req.output_bytes, k.output, req.output_bytes) ||
                overlap(j.output, req.output_bytes, k.a, req.a_count * bytes) ||
                (req.b_count && overlap(j.output, req.output_bytes, k.b, req.b_count * bytes)))
                return {AXON_ALIAS, 0};
        }
    }

    // Threaded BLAS performs its own admission. Independent single-thread
    // plans can instead use the outer arena. Never nest the two schedulers.
    const bool inner = spec.vendor_threads > 1;
    const bool outer = options_.backend == Parallel::tbb ||
        (options_.backend == Parallel::automatic && p.profile == Profile::throughput);
    std::size_t n = !inner && outer && !inside_batch && executor_ ?
        std::min(p.thread_limit, jobs.size()) : 1;
    if (spec.op != AXON_NUMERIC_MATMUL && operation.provider() == AXON_NUMERIC_ONEMKL)
        n = std::min<std::size_t>(n, spec.slots);
    if (n > 1 && !executor_->fresh(p.hardware)) n = 1;
    if (!inner && !p.cpu_slots->try_acquire(n)) return {AXON_NUMERIC_BUSY, 0};
    struct Guard {
        detail::CpuSlots* slots;
        std::size_t count;
        ~Guard() { if (slots) slots->release(count); }
    } guard{inner ? nullptr : p.cpu_slots.get(), n};
    std::atomic<int> status{AXON_OK};
    auto one = [&](std::size_t i) noexcept {
        if (status.load(std::memory_order_relaxed)) return;
        const auto& j = jobs[i];
        auto code = operation.try_execute(j.a, j.a_count, j.b, j.b_count, j.output, j.output_count);
        if (code != AXON_OK) status.store(code.value_or(AXON_NUMERIC_BUSY), std::memory_order_relaxed);
    };
    const auto workers = static_cast<unsigned>(n);
    if (workers > 1) {
        if (!executor_->run(workers, jobs.size(), one)) return {AXON_INTERNAL, workers};
    } else {
        detail::Placement scope;
        if (!scope.bind(p.execution_cpus)) return {AXON_INTERNAL, 0};
        for (std::size_t i = 0; i < jobs.size(); ++i) one(i);
        if (!scope.restore()) return {AXON_INTERNAL, 1};
    }
    return {status.load(std::memory_order_relaxed), workers};
}

namespace {
BatchResult dispatch(const RuntimePlan& p, detail::Executor* executor,
                     std::span<const MathJob> jobs, unsigned forced_threads) {
    if (const auto error = preflight(jobs)) return {error, 0};
    const auto batch = static_cast<unsigned>(jobs.size());
    const auto key = shape_of(jobs[0].input, jobs[0].seed != nullptr, batch);
    const bool homogeneous = std::ranges::all_of(jobs, [&](const auto& j) {
        return same(key, shape_of(j.input, j.seed != nullptr, batch));
    });
    const auto* entry = homogeneous ? find(p, key) : nullptr;
    unsigned n = forced_threads ? std::min(batch, forced_threads) : entry ? entry->threads : 1;
    const auto slot = entry ? entry - p.shapes.data() : 0;
    const bool timed = n > 1 && !forced_threads;
    // Avoid affinity and cgroup syscalls when the call is already known to be
    // serial. The next potential parallel call still rechecks the limits.
    if (n > 1 && (inside_batch || !executor || (timed && !executor->warm(slot)) ||
                  !executor->fresh(p.hardware))) n = 1;

    // Preserve legacy integer-batch admission for unconstrained callers.
    // Explicit shared resource domains also account for this outer arena.
    if (p.cpu_lease && !p.cpu_slots->try_acquire(n)) return {AXON_NUMERIC_BUSY, 0};
    struct Admission {
        const RuntimePlan& plan;
        unsigned threads;
        ~Admission() { if (plan.cpu_lease) plan.cpu_slots->release(threads); }
    } admission{p, n};
    std::atomic<int> status{AXON_OK};
    auto one = [&](std::size_t i) noexcept {
        const auto& j = jobs[i];
        const auto kernel = entry ? entry->kernel : detail::select_kernel(p, j.input, j.seed != nullptr);
        const auto code = math::fill_forward(kernel, &j.input, j.seed, j.seed_count,
                                              j.output, j.output_count);
        if (code) status.store(code, std::memory_order_relaxed);
    };
    if (n > 1) {
        if (!executor->run(n, batch, one)) return {AXON_INTERNAL, n};
    } else {
        detail::Placement scope;
        if (!scope.bind(p.execution_cpus)) return {AXON_INTERNAL, 0};
        for (std::size_t i = 0; i < batch; ++i) one(i);
        if (!scope.restore()) return {AXON_INTERNAL, 1};
    }
    if (timed && executor) executor->completed(slot);
    return {status.load(std::memory_order_relaxed), n};
}
} // namespace
} // namespace axon
