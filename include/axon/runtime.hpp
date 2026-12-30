#pragma once

#include "benchmark.hpp"
#include "core/profile.hpp"
#include "profile_directory.hpp"
#include "hardware.hpp"
#include "resources.hpp"
#include "task/realtime.hpp"
#include "memory/pool.hpp"
#include "memory/budget.hpp"
#include "runtime.h"
#include "numeric.hpp"
#include "math/kernel.hpp"
#include "net/config.hpp"

#include <array>
#include <chrono>
#include <memory>
#include <span>
#include <vector>
#include <filesystem>
#include <expected>
#include <optional>
#include <utility>

namespace axon {

enum class Optimization { automatic, manual };
enum class Workload { frames, thread };
// Automatic keeps the historical Peer default in a combined build. Realtime
// workers always use LocalPeer. The resolved choice is in RuntimePlan.
enum class ThreadEndpoint { automatic, local, peer };
enum class PoolPolicy { automatic, required };
enum class Parallel { automatic, serial, tbb };
enum class CacheStatus { disabled, hit, written, unavailable };

using MathShape = axon_shape;
using MathJob = axon_math_job;

struct RuntimeOptions {
    Optimization optimization = Optimization::automatic;
    std::size_t memory_budget = 0;  // opt in to pooling, payload bytes per runtime or Peer
    Profile profile = Profile::balanced;
    std::size_t columns = 256;  // representative contiguous i64 row
    std::size_t frame_bytes = 1024;  // representative size and maximum pooled request
    std::size_t simultaneous = 1;
    Workload workload = Workload::frames;
    bool tune_affinity = false;  // thread only, never pins the calling thread
    bool local_frame_pool = false;  // only the creating thread will prepare frames
    bool tune_requests = false;  // opt in to a bounded outstanding future count
    std::filesystem::path cache_directory{};  // existing private directory, empty disables I/O
    bool retune = false;
    PoolPolicy pool_policy = PoolPolicy::automatic;
    std::size_t calibration_budget_bytes = 4 * 1024 * 1024;
    Parallel backend = Parallel::automatic;
    std::size_t max_threads = 0;  // 0 follows hardware limits
    std::vector<NumericOptions> numeric{}; // prepared at initialize()
    std::vector<MathShape> shapes{}; // at most 8. Empty uses standard presets.
    std::shared_ptr<memory::MemoryBudget> managed_budget{};
    std::uint64_t expected_calls{}, prepare_budget_us{}; // 0 means unspecified
    bool cache_only{}, tune_kernels{};
    std::size_t mixed_fft_points{}; // optional thread affinity calibration
    // Skip i64 benchmarks and oneTBB setup. Integer calls remain usable serially.
    bool numeric_only{};

    // Optional placement of managed workers and batch jobs. A NUMA node
    // restricts placement to its allowed CPUs and first-touches frame pools there.
    std::vector<int> cpus{};
    std::optional<int> numa_node{}, worker_cpu{};
    std::shared_ptr<RuntimeResources> resources{};
    std::optional<task::RealtimeOptions> realtime{};  // LocalPeer only
    bool lock_frame_pool{};  // standalone frames, fixed capacity only
    ThreadEndpoint thread_endpoint = ThreadEndpoint::automatic;
    std::optional<std::size_t> queue_slots{}; // thread only, defaults to simultaneous
    // Reserve validation scratch for both integer and numeric batches. Nonzero
    // capacity is also a hard batch limit. Prepared numeric plans otherwise
    // reserve their own scratch. Slots are independent of execution workers.
    std::size_t batch_capacity{};
    unsigned batch_slots{1}; // 1..32 simultaneous unordered validations

    // Opt in to persistent CPU calibration. Plain RuntimeOptions keeps file I/O disabled.
    [[nodiscard]] static RuntimeOptions automatic() {
        RuntimeOptions options;
        options.cache_directory = profile_directory();
        return options;
    }
};

namespace detail { class BatchWorkspace; }

// One call of a prepared out-of-place plan. Counts are real scalar elements.
struct NumericJob {
    const void* a;
    std::uint64_t a_count;
    const void* b;
    std::uint64_t b_count;
    void* output;
    std::uint64_t output_count;
};
struct BatchResult {
    std::int32_t status;
    unsigned threads; // requested partitions for this invocation, 0 if rejected
};

// The idle interval applies only to synthetic preparation trials. Running a
// plan does not sleep, allocate calibration buffers or change its selection.
class NumericBatchPlan {
    friend class Runtime;
    NumericPlan operation_;
    std::size_t count_;
    std::chrono::microseconds idle_;
    unsigned threads_ = 1;
    CacheStatus cache_{};
    std::array<benchmark::Samples, 4> samples_{}; // serial vs 2, 4, 8 and 16 partitions
    std::shared_ptr<detail::BatchWorkspace> workspace_;
    NumericBatchPlan(const NumericPlan& op, std::size_t count, std::chrono::microseconds idle)
        : operation_(op), count_(count), idle_(idle) {}
public:
    [[nodiscard]] std::size_t count() const noexcept { return count_; }
    [[nodiscard]] std::chrono::microseconds idle() const noexcept { return idle_; }
    [[nodiscard]] unsigned threads() const noexcept { return threads_; }
    [[nodiscard]] CacheStatus cache() const noexcept { return cache_; }
    [[nodiscard]] auto samples() const noexcept { return samples_; }
    // Index storage for all validator slots. Can be shared with other plans.
    [[nodiscard]] std::size_t validation_bytes() const noexcept;
};

inline constexpr std::array<unsigned, 5> positive_percent{0, 5, 50, 85, 100};
inline constexpr std::size_t max_shapes = 8;

struct ShapePlan {
    MathShape shape{};
    math::Kernel kernel{}, candidate{};
    std::size_t workspace_bytes{};
    bool skipped{}; // calibration payload exceeds its budget
    unsigned threads = 1;
    std::array<benchmark::Samples, positive_percent.size()> distributions{};
    std::array<benchmark::Samples, 4> parallel{}; // serial vs 2, 4, 8, 16
    std::array<benchmark::Samples, 4> dispatch{}; // confirm full-call latency
};

// Wall-clock time for the first successful initialize(). Worker construction,
// external prepare_numeric() calls and the first request are outside this scope.
struct RuntimeTimings {
    std::uint64_t hardware_ns{}, planning_ns{}, cache_load_ns{}, cache_save_ns{};
    std::uint64_t calibration_ns{}, numeric_ns{}, pool_ns{}, total_ns{};
};

struct RuntimePlan {
    hardware::Profile hardware;
    math::Kernel kernel = math::Kernel::baseline;
    math::Kernel candidate = math::Kernel::baseline;
    std::optional<memory::SizeClass> pool;
    std::optional<int> peer_cpu;
    std::size_t request_slots{};
    // pairs == 0 means the comparison was not run.
    benchmark::Samples math_samples, frame_samples, request_samples, affinity_samples;
    CacheStatus cache = CacheStatus::disabled;
    // Planned frame and request storage. For actual reservations see budget_stats().
    std::size_t calibration_peak_bytes{}, reserved_payload_bytes{};
    bool math_skipped{}, frame_skipped{}, request_skipped{}, affinity_skipped{};
    std::array<ShapePlan, max_shapes> shapes{};
    std::size_t shape_count{};
    std::size_t thread_limit = 1;
    std::string tbb_version;
    std::vector<NumericPlan> numeric;
    bool calibration_incomplete{};
    std::optional<int> compute_cpu;
    Profile profile = Profile::balanced;
    std::size_t cpu_limit = 1;
    std::vector<int> execution_cpus;
    std::optional<int> numa_node{};
    std::optional<task::RealtimeOptions> realtime{};
    std::shared_ptr<void> cpu_lease;
    std::shared_ptr<detail::CpuSlots> cpu_slots;
    bool frame_pool_locked{};
    ThreadEndpoint thread_endpoint = ThreadEndpoint::automatic;
    std::size_t queue_slots{};
    RuntimeTimings timings{};
};

namespace detail { class Executor; struct PythonCpuArena; }

namespace tuner {
// Pure decision rule. The current implementation wins ambiguous comparisons.
[[nodiscard]] bool faster(const benchmark::Samples&, Profile) noexcept;
[[nodiscard]] bool accept_parallel(const benchmark::Samples&, Profile) noexcept;
}  // namespace tuner

// Initialize before sharing. Decisions and storage are private to this instance.
// No process globals, background measurements or changes to the calling mask.
class ArrayContext;
struct ArrayOptions;
class Runtime {
    friend class ArrayContext;
    friend struct detail::PythonCpuArena;
    const RuntimePlan& initialize_impl(bool derive_host_budget);
    RuntimeOptions options_;
    NumericPlan prepare_numeric_impl(NumericOptions, NumericAlignment, std::uint64_t,
                                     NumericSelection*, const TuningCosts*) const;
    std::optional<RuntimePlan> plan_;
    std::optional<memory::Pool> pool_;
    std::shared_ptr<detail::Executor> executor_;
    std::shared_ptr<detail::NumericFiles> numeric_files_;
    std::shared_ptr<detail::BatchWorkspace> batch_workspace_;
    BatchResult dispatch_numeric(const NumericPlan&, std::span<const NumericJob>, std::size_t,
                                 detail::BatchWorkspace*) const;
public:
    explicit Runtime(RuntimeOptions options = {});
    const RuntimePlan& initialize();
    // Construct and initialize before handing the runtime to other callers.
    [[nodiscard]] static Runtime start(RuntimeOptions options = {}) {
        Runtime runtime(std::move(options));
        runtime.initialize();
        return runtime;
    }
    [[nodiscard]] ArrayContext arrays(const ArrayOptions&) const;
    [[nodiscard]] ArrayContext arrays() const;
    [[nodiscard]] const RuntimePlan& plan() const;
    [[nodiscard]] NumericPlan prepare_numeric(NumericOptions) const;
    [[nodiscard]] NumericPlan prepare_numeric(NumericOptions, NumericAlignment) const;
    // Override only the preparation cost horizon, without changing other plans.
    [[nodiscard]] NumericPlan prepare_numeric(NumericOptions, NumericAlignment,
                                               std::uint64_t expected_calls) const;
    [[nodiscard]] NumericPlan prepare_numeric(NumericOptions, NumericAlignment,
                                               std::uint64_t expected_calls, NumericSelection*) const;
    // Gate automatic trials on the estimated net saving for this call count.
    [[nodiscard]] NumericPlan prepare_numeric(NumericOptions, NumericAlignment,
                                               std::uint64_t expected_calls, const TuningCosts&,
                                               NumericSelection* = nullptr) const;
    // Inspect the array layout and alignment without retaining pointers or
    // reading user data. All calibration uses independent synthetic buffers.
    template<math::Real T>
    [[nodiscard]] NumericPlan prepare_matmul(math::MatrixView<T> a, math::MatrixView<T> b,
                                           std::type_identity_t<std::span<T>> out) const;
    template<math::Real T>
    [[nodiscard]] NumericPlan prepare_gemv(math::MatrixView<T> a, std::type_identity_t<std::span<const T>> x,
                                         std::type_identity_t<std::span<T>> y) const {
        return prepare_matmul(a, math::MatrixView<T>{x, x.size(), 1}, y);
    }
    [[nodiscard]] ShapePlan selection(const MathShape&) const;
    // Independent matrices only. All views and cross-job aliases are checked
    // before execution. Keep every buffer and descriptor alive until return.
    [[nodiscard]] std::int32_t fill_forward_batch(std::span<const MathJob>) const;
    [[nodiscard]] BatchResult run_batch(std::span<const MathJob>) const;
    // Uses one parallel layer only. Inputs may be shared, outputs must be disjoint.
    [[nodiscard]] BatchResult run_numeric_batch(const NumericPlan&, std::span<const NumericJob>) const;
    // Opt in to measuring complete batches outside the execution path. The
    // number of jobs passed to run must match the prepared count.
    [[nodiscard]] NumericBatchPlan prepare_numeric_batch(const NumericPlan&, std::size_t count,
        std::chrono::microseconds idle = {}) const;
    [[nodiscard]] BatchResult run_numeric_batch(const NumericBatchPlan&, std::span<const NumericJob>) const;
    // Recheck cgroup/affinity after a limits change. A stale executor stays
    // serial until a new runtime is initialized.
    [[nodiscard]] bool refresh_limits() const;
    [[nodiscard]] std::int32_t fill_forward(const math::I64View*, const std::int64_t* seed,
        std::uint64_t seed_count, std::int64_t* output, std::uint64_t output_count) const;
    // Local frame workload. The selected fixed pool never overflows to the heap.
    [[nodiscard]] std::expected<bulk::Frame, status> try_frame(
        std::size_t bytes, const bulk::Producer& fill) const;
    [[nodiscard]] std::optional<memory::PoolStats> pool_stats() const;
    [[nodiscard]] auto managed_budget() const noexcept { return options_.managed_budget; }
    [[nodiscard]] std::optional<memory::BudgetStats> budget_stats() const {
        if (!options_.managed_budget) return {};
        return options_.managed_budget->stats();
    }
    // Thread workload only. Preserve explicit user settings. Reject a mismatch.
    void apply(bulk::Config&) const;
    [[nodiscard]] bulk::Config thread_config(std::string target) const;
#ifdef AXON_HAS_BULK
    // Only opt into parallel dispatch for independent RPCs. Explicit channel
    // settings win. This configures a client, never an RT callback or a server.
    [[nodiscard]] bulk::Config network_config(bulk::Config, std::size_t independent_requests = 1) const;
#endif
};

}  // namespace axon
