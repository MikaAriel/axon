#include "runtime_detail.hpp"
#include "math_origin.hpp"
#include "hardware_detail.hpp"
#include "numeric_workspace.hpp"
#include "paired.hpp"
#include "tbb_backend.hpp"
#include "placement.hpp"

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <locale>
#include <mutex>
#include <numeric>
#include <poll.h>
#include <random>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <sys/inotify.h>
#include <thread>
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

MathShape shape_of(const math::I64View& v, bool seeded, unsigned batch = 1) noexcept {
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

using Word = std::uint32_t;
constexpr std::size_t inline_words = 128;
using IndexStorage = std::vector<Word, memory::BudgetAllocator<Word>>;
thread_local bool inside_batch = false;
} // namespace

namespace detail {
// The validator runs before CPU admission. Use a separate, bounded lease and
// release it before dispatch, even on an invalid layout or a busy executor.
class BatchWorkspace {
    std::atomic<Word> busy_{};
    const std::size_t count_;
    const unsigned slots_;
    IndexStorage index_;
public:
    BatchWorkspace(const RuntimeOptions& options, std::size_t count)
        : count_(count), slots_(options.batch_slots),
          index_(count * slots_, memory::BudgetAllocator<Word>{options.managed_budget}) {}

    std::size_t bytes() const noexcept { return index_.size() * sizeof(Word); }
    struct Lease {
        BatchWorkspace* pool{};
        Word bit{};
        Word* data{};
        Lease() = default;
        Lease(const Lease&) = delete;
        ~Lease() {
            if (pool) pool->busy_.fetch_and(~bit, std::memory_order_release);
        }
    };
    bool acquire(Lease& lease, std::size_t words) noexcept {
        if (words > count_) return false;
        for (unsigned i = 0; i < slots_; ++i) {
            const auto bit = Word{1} << i;
            if (!(busy_.fetch_or(bit, std::memory_order_acquire) & bit)) {
                lease.pool = this;
                lease.bit = bit;
                lease.data = index_.data() + i * count_;
                return true;
            }
        }
        return false;
    }
};

std::shared_ptr<BatchWorkspace> prepare_batch_workspace(const RuntimeOptions& options,
                                                         std::size_t count) {
    if (!options.batch_slots || options.batch_slots > 32 || count > UINT32_MAX ||
        count > PTRDIFF_MAX / sizeof(Word) / options.batch_slots)
        throw std::invalid_argument("invalid batch workspace dimensions");
    if (count <= inline_words) return {};
    return std::allocate_shared<BatchWorkspace>(memory::BudgetAllocator<BatchWorkspace>{
        options.managed_budget}, options, count);
}
} // namespace detail

std::size_t NumericBatchPlan::validation_bytes() const noexcept {
    return workspace_ ? workspace_->bytes() : 0;
}

namespace {
using detail::BatchPath;
using detail::BatchCheck;

std::uintptr_t address(const void* p) noexcept { return reinterpret_cast<std::uintptr_t>(p); }

// Each descriptor and the end address of every accessible range have already
// been validated. Never sort jobs themselves or retain pointers across calls.
template<class Job, class Bytes, class Inputs>
BatchCheck check_outputs(std::span<const Job> jobs, const RuntimeOptions& options,
                         detail::BatchWorkspace* pool, Bytes bytes, Inputs inputs) {
    const auto n = jobs.size();
    const auto start = [&](std::size_t i) { return address(jobs[i].output); };
    const auto finish = [&](std::size_t i) { return start(i) + bytes(jobs[i]); };
    auto lo = start(0), hi = lo;
    bool ordered = true;
    for (const auto& job : jobs) {
        const auto size = bytes(job);
        if constexpr (std::is_same_v<Job, NumericJob>)
            if (overlap(job.output, size, jobs.data(), jobs.size_bytes())) return {AXON_ALIAS};
        const auto begin = address(job.output);
        ordered &= begin >= hi;
        hi = begin + size;
    }

    // With disjoint sorted outputs, ends are also sorted. For shared input
    // and output slabs, only the first output ending after a read can overlap.
    const auto check_reads = [&](const Word* index, BatchPath path) -> BatchCheck {
        const auto at = [&](std::size_t i) { return index ? std::size_t(index[i]) : i; };
        const auto conflict = [&](const void* ptr, std::size_t size) {
            const auto begin = address(ptr), end = begin + size;
            if (begin >= hi || end <= lo) return false;
            if (path == BatchPath::bitmap) return true;
            std::size_t left = 0, right = n;
            while (left < right) {
                const auto middle = left + (right - left) / 2;
                if (finish(at(middle)) <= begin) left = middle + 1;
                else right = middle;
            }
            return left != n && start(at(left)) < end;
        };
        for (const auto& job : jobs)
            if (inputs(job, conflict)) return {AXON_ALIAS, path};
        return {AXON_OK, path};
    };
    if (ordered) return check_reads(nullptr, BatchPath::ordered);

    // If N equal intervals fit exactly in their bounding range, any valid
    // permutation must occupy each aligned slot once. No sorting necessary.
    const auto unit = bytes(jobs.front());
    bool equal = true;
    for (const auto& job : jobs) {
        equal &= bytes(job) == unit;
        lo = std::min(lo, address(job.output));
        hi = std::max(hi, address(job.output) + bytes(job));
    }
    const bool dense = equal && n <= UINTPTR_MAX / unit && hi - lo == n * unit;
    const auto words = dense ? (n - 1) / 32 + 1 : n;
    Word local[inline_words];
    Word* data = local;
    detail::BatchWorkspace::Lease lease;
    std::optional<IndexStorage> temporary;
    if (words > inline_words) {
        if (pool) {
            if (!pool->acquire(lease, words)) return {AXON_NUMERIC_BUSY};
            data = lease.data;
        } else {
            // Only unprepared, non-RT calls with no configured pool can grow.
            if (options.pool_policy == PoolPolicy::required || options.realtime || options.batch_capacity)
                return {AXON_POOL_EXHAUSTED};
            try { temporary.emplace(words, memory::BudgetAllocator<Word>{options.managed_budget}); }
            catch (const std::bad_alloc&) { return {AXON_POOL_EXHAUSTED}; }
            data = temporary->data();
        }
    }
    if (dense) {
        std::fill_n(data, words, Word{});
        for (const auto& job : jobs) {
            const auto offset = address(job.output) - lo;
            if (offset % unit) return {AXON_ALIAS, BatchPath::bitmap};
            const auto slot = offset / unit; // end <= hi, so slot < n
            auto& word = data[slot / 32];
            const auto bit = Word{1} << (slot % 32);
            if (word & bit) return {AXON_ALIAS, BatchPath::bitmap};
            word |= bit;
        }
        return check_reads(nullptr, BatchPath::bitmap);
    }

    std::iota(data, data + n, Word{});
    std::sort(data, data + n, [&](Word a, Word b) { return start(a) < start(b); });
    for (std::size_t i = 1; i < n; ++i)
        if (finish(data[i-1]) > start(data[i])) return {AXON_ALIAS, BatchPath::indexed};
    return check_reads(data, BatchPath::indexed);
}
} // namespace

detail::BatchCheck detail::check_math_batch(std::span<const MathJob> jobs,
                                            const RuntimeOptions& options, BatchWorkspace* pool) {
    if (jobs.empty()) return {AXON_BAD_LAYOUT};
    if (jobs.size() > PTRDIFF_MAX / sizeof(MathJob) || jobs.size() > UINT32_MAX ||
        jobs.size_bytes() > UINTPTR_MAX - address(jobs.data())) return {AXON_OVERFLOW};
    if (options.batch_capacity && jobs.size() > options.batch_capacity) return {AXON_POOL_EXHAUSTED};
    for (const auto& j : jobs) {
        const int code = math::validate(&j.input, j.seed, j.seed_count, j.output, j.output_count);
        if (code) return {code};
        if (overlap(j.output, j.output_count * width, jobs.data(), jobs.size_bytes())) return {AXON_ALIAS};
    }
    return check_outputs(jobs, options, pool,
        [](const MathJob& j) { return std::size_t(j.output_count * width); },
        [](const MathJob& j, auto& conflict) {
            const auto& v = j.input;
            const auto span = (v.rows - 1) * v.row_stride_bytes + (v.cols - 1) * v.col_stride_bytes + width;
            return conflict(v.data, span) || (j.seed && conflict(j.seed, j.seed_count * width));
        });
}

detail::BatchCheck detail::check_numeric_batch(const NumericPlan& operation,
        std::span<const NumericJob> jobs, const RuntimeOptions& options, BatchWorkspace* pool) {
    if (jobs.empty() || operation.options().inplace) return {AXON_BAD_LAYOUT};
    if (jobs.size() > PTRDIFF_MAX / sizeof(NumericJob) || jobs.size() > UINT32_MAX ||
        jobs.size_bytes() > UINTPTR_MAX - address(jobs.data())) return {AXON_OVERFLOW};
    if (options.batch_capacity && jobs.size() > options.batch_capacity) return {AXON_POOL_EXHAUSTED};
    for (const auto& job : jobs) {
        const int code = operation.validate(job.a, job.a_count, job.b, job.b_count,
                                            job.output, job.output_count);
        if (code) return {code};
    }
    const auto req = operation.requirements();
    const auto bytes = operation.options().precision / 8;
    return check_outputs(jobs, options, pool,
        [&](const NumericJob&) { return req.output_bytes; },
        [&](const NumericJob& j, auto& conflict) {
            return conflict(j.a, req.a_count * bytes) || (req.b_count && conflict(j.b, req.b_count * bytes));
        });
}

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
        // Resolve only beside the loaded math library. No search on PATH.
        const auto dir = math_origin().parent_path();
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

Kernel select_kernel(const RuntimePlan& p, const math::I64View& v, bool seeded) noexcept {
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
        entry.skipped = !automatic || (o.batch_capacity && s.batch > o.batch_capacity) ||
            bytes > o.calibration_budget_bytes ||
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
BatchResult dispatch(const RuntimePlan&, detail::Executor*, std::span<const MathJob>, unsigned,
                     const RuntimeOptions&, detail::BatchWorkspace*);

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

    benchmark::Samples confirm(const RuntimePlan& plan, detail::Executor* executor, unsigned threads,
                               const RuntimeOptions& options) {
        const auto& s = shape_;
        std::vector<MathJob> jobs(s.batch);
        for (std::size_t i = 0; i < s.batch; ++i) {
            jobs[i] = {{sizeof(math::I64View), 1, input_.data() + i * span_, span_ * width,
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
            const auto call = dispatch(plan, executor, jobs, tuned ? threads : 1, options, nullptr);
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
                const math::I64View v{sizeof(v), 1, input_.data() + i * span_, span_ * width,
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
            if (!cached) confirmation = trial->confirm(p, exec, n, o);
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
                    options_.backend == Parallel::tbb ? static_cast<unsigned>(plan().thread_limit) : 0,
                    options_, batch_workspace_.get());
}


BatchResult Runtime::run_numeric_batch(const NumericPlan& operation,
                                        std::span<const NumericJob> jobs) const {
    const bool outer = options_.backend == Parallel::tbb ||
        (options_.backend == Parallel::automatic && options_.profile == Profile::throughput);
    return dispatch_numeric(operation, jobs, outer ? jobs.size() : 1, batch_workspace_.get());
}

BatchResult Runtime::run_numeric_batch(const NumericBatchPlan& batch,
                                       std::span<const NumericJob> jobs) const {
    if (jobs.size() != batch.count_) return {AXON_BAD_LAYOUT, 0};
    return dispatch_numeric(batch.operation_, jobs, batch.threads_, batch.workspace_.get());
}

namespace {
std::size_t max_partitions(const RuntimePlan& p, const NumericPlan& op, std::size_t count) {
    if (op.options().vendor_threads > 1) return 1;
    auto n = std::min(p.thread_limit, count);
    if (op.options().op != AXON_NUMERIC_MATMUL && op.provider() == AXON_NUMERIC_ONEMKL)
        n = std::min<std::size_t>(n, op.options().slots);
    return n;
}

} // namespace

BatchResult Runtime::dispatch_numeric(const NumericPlan& operation, std::span<const NumericJob> jobs,
                                      std::size_t partitions, detail::BatchWorkspace* workspace) const {
    const auto& p = plan();
    if (!operation.belongs_to(p)) return {AXON_BAD_LAYOUT, 0};
    const auto checked = detail::check_numeric_batch(operation, jobs, options_, workspace);
    if (checked.status) return {checked.status, 0};
    const auto& spec = operation.options();

    // Threaded BLAS performs its own admission. Independent single-thread
    // plans can instead use the outer arena. Never nest the two schedulers.
    const bool inner = spec.vendor_threads > 1;
    auto n = !inside_batch && executor_ ? max_partitions(p, operation, partitions) : 1;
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
using PartitionSamples = std::array<benchmark::Samples, 4>;

std::string batch_key(const RuntimeOptions& options, const RuntimePlan& plan, const NumericPlan& op,
                      std::size_t count, std::chrono::microseconds idle, const std::string& fingerprint) {
    if (fingerprint.empty()) return {};
    const auto& s = op.options();
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "AXON-numeric-batch/1 " << detail::cache::identity(options, plan, true)
        << count << ' ' << idle.count() << ' ' << op.provider() << ' ' << s.op << ' ' << s.precision
        << ' ' << s.kernel << ' ' << s.m << ' ' << s.n << ' ' << s.k << ' ' << s.lda << ' ' << s.ldb
        << ' ' << s.slots << ' ' << bool(s.twiddles) << ' ' << std::fegetround()
        << ' ' << detail::cache::checksum(fingerprint);
    for (auto name : {"MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "MKL_DYNAMIC", "OMP_DYNAMIC",
                      "OMP_THREAD_LIMIT", "OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY",
                      "GOMP_SPINCOUNT"}) {
        if (const auto* value = std::getenv(name)) out << ' ' << name << '=' << detail::cache::checksum(value);
    }
    return out.str() + '\n';
}

std::string encode_batch(const std::string& key, const PartitionSamples& samples) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << key;
    for (const auto& s : samples) detail::cache::write_sample(out, s);
    const auto digest = detail::cache::checksum(out.view());
    out << digest << '\n';
    return out.str();
}

bool restore_batch(const RuntimeOptions& options, const std::string& key,
                   unsigned cap, PartitionSamples& samples) {
    const auto text = detail::cache::load(options, key, 640);
    if (text.empty()) return false;
    PartitionSamples parsed{};
    std::istringstream in(text.substr(key.size()));
    in.imbue(std::locale::classic());
    for (unsigned j = 0; j < parsed.size(); ++j)
        if (!detail::cache::parse(in, parsed[j], (2u << j) <= cap)) return false;
    if (encode_batch(key, parsed) != text) return false;
    samples = parsed;
    return true;
}

// Use one slab with disjoint inputs and contiguous outputs. A single nonzero
// term in each dot product or spectrum gives an exact, job-specific result.
template<class T, class Run>
PartitionSamples measure_batch(const NumericPlan& op, std::size_t count, unsigned cap,
                               std::chrono::microseconds idle,
                               const std::shared_ptr<memory::MemoryBudget>& budget, Run run) {
    const auto req = op.requirements();
    const auto& s = op.options();
    const auto per_input = req.a_count + req.b_count;
    detail::NumericStorage storage((per_input + req.output_count) * count * sizeof(T), budget);
    auto* inputs = static_cast<T*>(storage.data());
    auto* outputs = inputs + count * per_input;
    std::vector<NumericJob, memory::BudgetAllocator<NumericJob>> jobs(count,
        memory::BudgetAllocator<NumericJob>{budget});
    auto value = [](std::size_t j) { return static_cast<T>(1 + j % 127); };
    for (std::size_t j = 0; j < count; ++j) {
        benchmark::detail::TrialWindow::check();
        auto* a = inputs + j * per_input;
        auto* b = req.b_count ? a + req.a_count : nullptr;
        std::fill_n(a, per_input, T{});
        if (s.op == AXON_NUMERIC_MATMUL) {
            std::fill_n(a, req.a_count, value(j));
            std::fill_n(b, s.n, T{1});
        } else {
            const bool inverse = s.op == AXON_NUMERIC_IFFT || s.op == AXON_NUMERIC_IRFFT;
            a[0] = value(j) * (inverse ? s.n : 1);
        }
        jobs[j] = {a, req.a_count, b, req.b_count, outputs + j * req.output_count, req.output_count};
    }
    const bool complex = s.op != AXON_NUMERIC_MATMUL && s.op != AXON_NUMERIC_IRFFT;
    PartitionSamples samples{};
    for (unsigned k = 0; k < samples.size() && (2u << k) <= cap; ++k) {
        samples[k] = benchmark::detail::compare(1, [&](bool parallel, unsigned) {
            std::fill_n(outputs, req.output_count * count, T{-1});
            if (idle.count()) std::this_thread::sleep_for(idle);
            benchmark::detail::TrialWindow::check();
            const auto threads = parallel ? (2u << k) : 1u;
            const auto start = Clock::now();
            const auto result = run(jobs, threads);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
            if (result.status || result.threads != threads)
                throw NumericError(result.status ? result.status : AXON_NUMERIC_UNAVAILABLE,
                                   "numeric batch calibration unavailable");
            for (std::size_t j = 0; j < count; ++j) {
                for (std::size_t i = 0; i < req.output_count; ++i)
                    if (outputs[j * req.output_count + i] != (complex && i % 2 ? T{} : value(j)))
                        throw NumericError(AXON_INTERNAL, "incorrect numeric batch calibration output");
            }
            return static_cast<std::uint64_t>(ns.count());
        });
    }
    return samples;
}
} // namespace

NumericBatchPlan Runtime::prepare_numeric_batch(const NumericPlan& operation, std::size_t count,
                                                std::chrono::microseconds idle) const {
    const auto& p = plan();
    if (!count || count > PTRDIFF_MAX / sizeof(NumericJob) || count > UINT32_MAX ||
        (options_.batch_capacity && count > options_.batch_capacity) || idle.count() < 0 ||
        !operation.belongs_to(p) || operation.options().inplace)
        throw std::invalid_argument("invalid numeric batch");
    NumericBatchPlan result(operation, count, idle);
    result.workspace_ = batch_workspace_ ? batch_workspace_ : detail::prepare_batch_workspace(options_, count);
    const auto cap = static_cast<unsigned>(max_partitions(p, operation, count));
    if (!executor_ || cap < 2 || inside_batch || !executor_->fresh(p.hardware)) return result;
    if (options_.backend == Parallel::tbb) {
        result.threads_ = cap;
        return result;
    }
    const auto& o = options_;
    if (numeric_files_) result.cache_ = CacheStatus::unavailable;
    try {
        benchmark::detail::TrialWindow window(o.prepare_budget_us);
        const auto key = numeric_files_ ?
            batch_key(o, p, operation, count, idle, operation.batch_fingerprint(*numeric_files_)) : std::string{};
        if (!key.empty() && !o.retune && restore_batch(o, key, cap, result.samples_)) {
            result.cache_ = CacheStatus::hit;
        } else {
            if (o.cache_only || (o.expected_calls && o.expected_calls < 20)) return result;
            const auto req = operation.requirements();
            // Divide before multiplying so the byte cap also guards 32-bit builds.
            auto bytes = std::min<std::size_t>(o.calibration_budget_bytes, PTRDIFF_MAX);
            if (p.hardware.physical_memory && p.hardware.physical_memory < bytes)
                bytes = p.hardware.physical_memory;
            if (p.hardware.memory_limit && *p.hardware.memory_limit < bytes) bytes = *p.hardware.memory_limit;
            if (bytes / count < sizeof(NumericJob)) return result;
            auto elements = (bytes / count - sizeof(NumericJob)) / (operation.options().precision / 8);
            for (auto n : {req.a_count, req.b_count, req.output_count}) {
                if (n > elements) return result;
                elements -= n;
            }
            if (o.prepare_budget_us && static_cast<std::uint64_t>(idle.count()) > o.prepare_budget_us / 42)
                return result;
            std::unique_lock<std::mutex> guard;
            if (o.managed_budget) guard = std::unique_lock(o.managed_budget->calibration_mutex());
            auto run = [&](std::span<const NumericJob> jobs, unsigned threads) {
                return dispatch_numeric(operation, jobs, threads, result.workspace_.get());
            };
            result.samples_ = operation.options().precision == 32 ?
                measure_batch<float>(operation, count, cap, idle, o.managed_budget, run) :
                measure_batch<double>(operation, count, cap, idle, o.managed_budget, run);
            if (!key.empty() && detail::cache::save(o, key, encode_batch(key, result.samples_)))
                result.cache_ = CacheStatus::written;
        }
    } catch (benchmark::detail::Timeout) {
        return result;
    } catch (const std::bad_alloc&) {
        return result;
    }
    std::uint64_t best = UINT64_MAX;
    for (unsigned j = 0; j < result.samples_.size(); ++j) {
        const auto& sample = result.samples_[j];
        if (!tuner::accept_parallel(sample, p.profile)) continue;
        const auto time = p.profile == Profile::latency ? sample.candidate_p95_ns : sample.candidate_median_ns;
        if (time < best) {
            best = time;
            result.threads_ = 2u << j;
        }
    }
    return result;
}

namespace {
BatchResult dispatch(const RuntimePlan& p, detail::Executor* executor,
                     std::span<const MathJob> jobs, unsigned forced_threads,
                     const RuntimeOptions& options, detail::BatchWorkspace* workspace) {
    const auto check = detail::check_math_batch(jobs, options, workspace);
    if (check.status) return {check.status, 0};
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
