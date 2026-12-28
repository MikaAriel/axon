#include "runtime_detail.hpp"
#include "placement.hpp"
#include <cmath>
#include "numeric_module.hpp"
#include "reservation.hpp"
#include "paired.hpp"
#include <bit>
#include "net/request_pool.hpp"
#include "net/constraints.hpp"

#include <axon/net/config.hpp>
#include <axon/task/thread.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace axon {
namespace {
using math::Kernel;

Kernel candidate() {
    for (auto kernel : {Kernel::avx2, Kernel::neon})
        if (math::supported(kernel)) return kernel;
    return Kernel::baseline;
}

ThreadEndpoint endpoint(const RuntimeOptions& o) {
    if (o.workload == Workload::frames) {
        if (o.thread_endpoint != ThreadEndpoint::automatic || o.queue_slots)
            throw std::invalid_argument("endpoint and queue_slots require thread workload");
        return ThreadEndpoint::automatic;
    }
    auto selected = o.thread_endpoint;
    if (selected == ThreadEndpoint::automatic) {
#ifdef AXON_HAS_BULK
        selected = o.realtime ? ThreadEndpoint::local : ThreadEndpoint::peer;
#else
        selected = ThreadEndpoint::local;
#endif
    }
#ifdef AXON_RUNTIME_LOCAL
    if (selected == ThreadEndpoint::local) return selected;
#endif
#ifdef AXON_HAS_BULK
    if (selected == ThreadEndpoint::peer && !o.realtime) return selected;
#endif
    throw std::invalid_argument("thread endpoint unavailable for this build or realtime policy");
}

void validate(const RuntimeOptions& o) {
    if ((o.optimization != Optimization::automatic && o.optimization != Optimization::manual) ||
        (o.pool_policy != PoolPolicy::automatic && o.pool_policy != PoolPolicy::required) ||
        (o.profile != Profile::balanced && o.profile != Profile::embedded &&
         o.profile != Profile::latency && o.profile != Profile::throughput) ||
        (o.workload != Workload::frames && o.workload != Workload::thread))
        throw std::invalid_argument("unknown runtime mode");
    (void)endpoint(o);
    if (o.queue_slots && (*o.queue_slots < o.simultaneous || *o.queue_slots > bulk::detail::max_pending))
        throw std::invalid_argument("queue_slots must hold the calibrated burst and fit in 32 slots");
    if (o.realtime) {
#ifndef AXON_RUNTIME_LOCAL
        throw std::invalid_argument("realtime requires AXON_WITH_LOCAL");
#endif
        task::validate_realtime(*o.realtime);
        if (o.workload != Workload::thread || o.pool_policy != PoolPolicy::required ||
            o.tune_affinity || o.tune_requests)
            throw std::invalid_argument("realtime requires thread workload, fixed pools and no peer tuning");
    }
    if (o.lock_frame_pool && (o.workload != Workload::frames || o.pool_policy != PoolPolicy::required))
        throw std::invalid_argument("lock_frame_pool requires fixed frame workload");
    if (o.worker_cpu && o.workload != Workload::thread)
        throw std::invalid_argument("worker_cpu requires thread workload");
    if (o.tune_affinity && (o.worker_cpu || !o.cpus.empty() || o.numa_node))
        throw std::invalid_argument("affinity tuning conflicts with explicit placement");
    if ((o.tune_affinity || o.tune_requests) && o.workload != Workload::thread)
        throw std::invalid_argument("request/affinity tuning requires thread workload");
    if (o.cache_only && o.retune) throw std::invalid_argument("cache_only conflicts with retune");
    if (o.numeric_only && (!o.shapes.empty() ||
        (o.backend != Parallel::automatic && o.backend != Parallel::serial)))
        throw std::invalid_argument("numeric_only excludes i64 shapes and oneTBB");
    if (o.mixed_fft_points && (!o.tune_affinity || !std::has_single_bit(o.mixed_fft_points) ||
                               o.mixed_fft_points > 65536))
        throw std::invalid_argument("mixed FFT requires affinity tuning and 1..65536 power-of-two points");
    if (o.local_frame_pool && !o.memory_budget)
        throw std::invalid_argument("local_frame_pool requires a frame budget");
    if (!o.columns || o.columns > 4096 || !o.frame_bytes || o.frame_bytes > 65536 ||
        !o.simultaneous || o.simultaneous > (o.workload == Workload::thread ? 32U : 64U))
        throw std::invalid_argument("invalid calibration dimensions");
    if (o.cache_directory.native().find('\0') != std::string::npos)
        throw std::invalid_argument("invalid profile directory");
}

memory::SizeClass size_class(const RuntimeOptions& o) {
    constexpr auto n = memory::block_alignment;
    return {(o.frame_bytes + n - 1) / n * n, o.simultaneous, o.simultaneous};
}

bool can_pin(const RuntimeOptions& o, const hardware::Profile& hw) {
    return o.tune_affinity && hw.worker_limit() > 1;
}

void check_placement(const RuntimePlan& p) {
    if (p.compute_cpu && hardware::detect().cpu_quota != p.hardware.cpu_quota)
        throw std::invalid_argument("CPU quota changed since mixed calibration");
    if (task::allowed_cpus() != p.hardware.cpus)
        throw std::invalid_argument("Peer CPU mask changed since calibration");
}

std::size_t product(std::size_t n, std::size_t bytes) {
    if (n && bytes > std::numeric_limits<std::size_t>::max() / n)
        throw std::invalid_argument("runtime buffer size overflow");
    return n * bytes;
}

std::size_t sum(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::invalid_argument("runtime reservation overflow");
    return a + b;
}

bool exceeds_machine_limit(const hardware::Profile& h, std::size_t bytes) {
    return (h.physical_memory && bytes > h.physical_memory) ||
           (h.memory_limit && bytes > *h.memory_limit);
}

// Stages run sequentially. Charge the simultaneously live data buffers, not
// allocator metadata, library internals, stack space or whole-process RSS.
bool skip_trial(const RuntimeOptions& o, RuntimePlan& p, std::size_t bytes) {
    if (bytes > o.calibration_budget_bytes || exceeds_machine_limit(p.hardware, bytes)) return true;
    p.calibration_peak_bytes = std::max(p.calibration_peak_bytes, bytes);
    return false;
}

void plan_buffers(const RuntimeOptions& o, RuntimePlan& p) {
    const bool required = o.pool_policy == PoolPolicy::required;
    const bool automatic = o.optimization == Optimization::automatic;
    if (!required && !automatic) return;
    const auto spec = size_class(o);
    const auto n = o.simultaneous;
    const auto payload = product(n, spec.bytes);
    if ((required || o.memory_budget) && payload > o.memory_budget)
        throw std::invalid_argument("frame pool needs " + std::to_string(payload) + " payload bytes");
    if (required) {
        p.pool = spec;
        if (o.workload == Workload::thread) p.request_slots = sum(n, 1);
    } else if ((o.memory_budget || o.tune_requests || can_pin(o, p.hardware)) &&
               payload > 1024 * 1024) {
        throw std::invalid_argument("frame burst exceeds calibration limit");
    }
    const auto reserved = sum(payload, product(p.request_slots, bulk::detail::request_bytes));
    if (o.memory_budget && exceeds_machine_limit(p.hardware, reserved))
        throw std::invalid_argument("pool reservation exceeds machine limit, needs " +
                                    std::to_string(reserved) + " payload bytes");
    if (!automatic) return;
    if (p.candidate != Kernel::baseline)
        p.math_skipped = skip_trial(o, p, product(o.columns, 3 * 8 * sizeof(std::int64_t)));
    if (o.workload == Workload::frames) {
        if (!required && o.memory_budget) {
            // The heap batch and its handles coexist with the idle pool.
            const auto heap = product(n, sum(o.frame_bytes, sizeof(bulk::Frame)));
            p.frame_skipped = skip_trial(o, p, sum(payload, heap));
        }
        return;
    }
#ifdef AXON_RUNTIME_PEER
    // Charge two Peers conservatively before earlier tuning choices are
    // known. Reserve an equivalent completion allowance for heap promises.
    const auto requests = product(sum(n, 1), bulk::detail::request_bytes);
    const auto queue = bulk::detail::queue_storage_bytes(p.queue_slots);
    const auto peers = product(2, sum(payload, sum(requests, queue)));
    const auto bytes = sum(sum(peers, product(n, sizeof(bulk::Pending))),
                           product(o.mixed_fft_points, 3 * sizeof(float)));
    const bool frames = !required && o.memory_budget;
    const bool completions = !required && o.tune_requests;
    const bool affinity = can_pin(o, p.hardware);
    if ((frames || completions || affinity) && skip_trial(o, p, bytes)) {
        p.frame_skipped = frames;
        p.request_skipped = completions;
        p.affinity_skipped = affinity;
    }
#endif
}

void decide(const RuntimeOptions& o, RuntimePlan& plan) {
    const auto& sample = plan.math_samples;
    plan.kernel = math::preferred();
    if (tuner::faster(sample, o.profile)) plan.kernel = plan.candidate;
    else if (sample.pairs) {
        benchmark::Samples reverse{sample.candidate_median_ns, sample.candidate_p95_ns,
            sample.base_median_ns, sample.base_p95_ns, sample.pairs - sample.wins - sample.ties, sample.pairs, sample.ties};
        if (tuner::faster(reverse, o.profile)) plan.kernel = Kernel::baseline;
    }
    if (o.memory_budget && tuner::faster(plan.frame_samples, o.profile)) plan.pool = size_class(o);
    // A worker may still own the just-fulfilled promise when the next burst begins.
    if (o.tune_requests && tuner::faster(plan.request_samples, o.profile))
        plan.request_slots = o.simultaneous + 1;
    if (can_pin(o, plan.hardware) && tuner::faster(plan.affinity_samples, o.profile) &&
        (!o.mixed_fft_points || tuner::faster(plan.affinity_samples, Profile::embedded))) {
        plan.peer_cpu = plan.hardware.cpus.back();
        if (o.mixed_fft_points) plan.compute_cpu = plan.hardware.cpus.front();
    }
}
}  // namespace

bool tuner::faster(const benchmark::Samples& s, Profile profile) noexcept {
    // Require at least 60% of paired batches. Compare relative times without
    // multiplying uint64_t nanoseconds by constants that could overflow.
    if (!s.pairs || s.wins > s.pairs || s.ties > s.pairs - s.wins || 5ULL * s.wins < 3ULL * s.pairs ||
        !s.base_median_ns || !s.candidate_median_ns ||
        s.base_p95_ns < s.base_median_ns || s.candidate_p95_ns < s.candidate_median_ns)
        return false;
    const auto median = static_cast<double>(s.candidate_median_ns) / s.base_median_ns;
    const auto tail = static_cast<double>(s.candidate_p95_ns) / s.base_p95_ns;
    switch (profile) {
        case Profile::latency: return tail <= 0.95 && median <= 1.02;
        case Profile::throughput: return median <= 0.95;
        case Profile::embedded: return median <= 0.95 && tail <= 1.00;
        case Profile::balanced: return median <= 0.95 && tail <= 1.05;
    }
    return false;
}

bool tuner::accept_parallel(const benchmark::Samples& s, Profile profile) noexcept {
    if (!faster(s, profile)) return false;
    if (profile == Profile::throughput)
        return static_cast<double>(s.candidate_p95_ns) / s.base_p95_ns <= 1.10;
    return profile == Profile::latency || faster(s, Profile::embedded);
}

Runtime::Runtime(RuntimeOptions o) : options_(std::move(o)) {
    if (options_.resources) {
        const auto budget = options_.resources->budget();
        if (options_.managed_budget && options_.managed_budget != budget)
            throw std::invalid_argument("two different managed budgets");
        options_.managed_budget = budget;
    }
    validate(options_);
}

const RuntimePlan& Runtime::initialize() { return initialize_impl(false); }

const RuntimePlan& Runtime::initialize_impl(bool derive_host_budget) {
    if (plan_) return *plan_;
    const auto start = clock::now();
    auto elapsed = [](auto since) -> std::uint64_t {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - since).count();
    };
    const auto& o = options_;
    benchmark::detail::TrialWindow window(o.prepare_budget_us);
    RuntimePlan p;
    const auto detect_start = clock::now();
    p.hardware = hardware::detect();
    p.timings.hardware_ns = elapsed(detect_start);
    if (derive_host_budget) {
        // Only the private serial Python context uses this path. Its NumPy
        // arena and numeric plans must charge the very same finite budget.
        auto limit = std::uint64_t(std::numeric_limits<std::ptrdiff_t>::max());
        if (p.hardware.physical_memory) limit = std::min(limit, p.hardware.physical_memory);
        if (p.hardware.memory_limit) limit = std::min(limit, *p.hardware.memory_limit);
        if (!limit) throw std::bad_alloc{};
        options_.managed_budget = std::make_shared<memory::MemoryBudget>(limit);
    }
    const auto plan_start = clock::now();
    p.thread_endpoint = endpoint(o);
    if (o.workload == Workload::thread) p.queue_slots = o.queue_slots.value_or(o.simultaneous);
    p.profile = o.profile;
    p.realtime = o.realtime;
    p.numa_node = o.numa_node;
    p.execution_cpus = o.cpus;
    const auto& allowed = p.hardware.cpus;
    const auto* eligible = &allowed;
    if (o.numa_node) {
        const auto& nodes = p.hardware.numa_nodes;
        auto it = std::ranges::find(nodes, *o.numa_node, &hardware::NumaNode::id);
        if (it == nodes.end()) throw std::invalid_argument("NUMA node unavailable");
        eligible = &it->cpus;
        if (p.execution_cpus.empty() && !o.worker_cpu) p.execution_cpus = *eligible;
    }
    if (p.execution_cpus.empty() && o.worker_cpu) p.execution_cpus.push_back(*o.worker_cpu);
    if (!p.execution_cpus.empty()) {
        auto& cpus = p.execution_cpus;
        std::ranges::sort(cpus);
        if (std::adjacent_find(cpus.begin(), cpus.end()) != cpus.end())
            throw std::invalid_argument("duplicate CPU in runtime placement");
        for (int cpu : cpus)
            if (cpu < 0 || cpu >= CPU_SETSIZE || std::ranges::find(*eligible, cpu) == eligible->end())
                throw std::invalid_argument("CPU outside allowed mask or NUMA node");
        if (o.workload == Workload::thread) {
            p.peer_cpu = o.worker_cpu.value_or(cpus.front());
            if (!std::ranges::binary_search(cpus, *p.peer_cpu))
                throw std::invalid_argument("worker CPU outside runtime placement");
        }
    }
    if (o.resources) {
        if (p.execution_cpus.empty()) throw std::invalid_argument("shared resources require explicit CPU placement");
        p.cpu_lease = o.resources->claim(p.execution_cpus, p.hardware.cpu_quota &&
            *p.hardware.cpu_quota <= CPU_SETSIZE ? static_cast<std::size_t>(std::ceil(*p.hardware.cpu_quota)) : 0);
    }
    p.cpu_limit = p.hardware.worker_limit();
    if (!p.execution_cpus.empty()) p.cpu_limit = std::min(p.cpu_limit, p.execution_cpus.size());
    if (o.max_threads) p.cpu_limit = std::min(p.cpu_limit, o.max_threads);
    p.cpu_slots = std::make_shared<detail::CpuSlots>(p.cpu_limit);
    auto batch_workspace = detail::prepare_batch_workspace(o, o.batch_capacity);
    p.kernel = math::preferred();
    const bool automatic = o.optimization == Optimization::automatic;
    if (automatic && !o.numeric_only) p.candidate = candidate();
    plan_buffers(o, p);
    std::shared_ptr<detail::Executor> executor;
    if (!o.numeric_only) {
        executor = detail::prepare_shapes(o, p);
        detail::configure_shapes(o, p);
    } else p.math_skipped = true;

    const bool numeric_caching = automatic && o.calibration_budget_bytes && !o.cache_directory.empty();
    const bool tune_runtime = automatic && (!o.numeric_only ||
        (o.pool_policy != PoolPolicy::required && (o.memory_budget || o.tune_requests)) ||
        can_pin(o, p.hardware));
    const bool caching = tune_runtime && numeric_caching;
    p.timings.planning_ns = elapsed(plan_start);
    std::optional<memory::Pool> pool;
    auto reserve = [&] {
        const auto pool_start = clock::now();
        detail::Placement placement;
        if (!placement.bind(p.execution_cpus)) throw std::runtime_error("pool placement failed");
        pool.emplace(memory::detail::reserve_pool("frame pool", {&*p.pool, 1},
                                                  o.local_frame_pool, o.managed_budget));
        if (o.lock_frame_pool) {
            pool->lock_pages();
            p.frame_pool_locked = true;
        }
        if (!placement.restore()) throw std::runtime_error("cannot restore pool creator affinity");
        p.timings.pool_ns = elapsed(pool_start);
    };
    if (o.workload == Workload::frames && p.pool) reserve();

    bool hit = false;
    if (caching && !o.retune) {
        const auto load_start = clock::now();
        hit = detail::load_samples(o, p);
        p.timings.cache_load_ns = elapsed(load_start);
    }
    if (hit) {
        p.cache = CacheStatus::hit;
        const auto selection_start = clock::now();
        decide(o, p);
        detail::tune_shapes(o, p, executor.get(), true);
        p.timings.planning_ns += elapsed(selection_start);
    } else if (tune_runtime) {
        auto calibrate = [&] {
            std::unique_lock<std::mutex> guard;
            memory::Reservation scratch;
            if (o.managed_budget) {
                guard = std::unique_lock(o.managed_budget->calibration_mutex());
                try { scratch = o.managed_budget->reserve(p.calibration_peak_bytes); }
                catch (const std::bad_alloc&) { return false; }
            }
            window.check();
            if (p.candidate != Kernel::baseline && !p.math_skipped)
                p.math_samples = benchmark::measure_math(p.candidate, o.columns);
#ifdef AXON_RUNTIME_PEER
            // Peer trials charge real queue, frame, promise and vector allocations
            // to this same budget. Drop the synthetic allowance while they run.
            if (o.workload == Workload::thread) scratch.reset();
#endif
            if (o.memory_budget && o.pool_policy == PoolPolicy::automatic && !p.frame_skipped) {
                if (o.workload == Workload::frames)
                    p.frame_samples = benchmark::measure_frames(o.frame_bytes, o.simultaneous, o.local_frame_pool);
#ifdef AXON_RUNTIME_PEER
                else
                    p.frame_samples = detail::measure_peer(o, p, detail::PeerTrial::frames);
#endif
            }
            decide(o, p);
#ifdef AXON_RUNTIME_PEER
            if (o.tune_requests && o.pool_policy == PoolPolicy::automatic && !p.request_skipped) {
                p.request_samples = detail::measure_peer(o, p, detail::PeerTrial::requests);
                decide(o, p);
            }
            if (can_pin(o, p.hardware) && !p.affinity_skipped) {
                p.affinity_samples = detail::measure_peer(o, p, detail::PeerTrial::affinity);
                decide(o, p);
            }
            if (o.managed_budget && o.workload == Workload::thread)
                scratch = o.managed_budget->reserve(p.calibration_peak_bytes);
#endif
            detail::tune_shapes(o, p, executor.get(), false);
            window.check();
            return true;
        };
        // Only publish a complete trial. A timed-out partial distribution
        // cannot be used for either selection or a subsequent cache hit.
        const auto defaults = p;
        const auto trial_start = clock::now();
        const bool run_trials = !o.cache_only && !(o.expected_calls && o.expected_calls < 20);
        try {
            p.calibration_incomplete = !run_trials || !calibrate();
        } catch (benchmark::detail::Timeout) {
            p = defaults;
            p.calibration_incomplete = true;
        } catch (const std::bad_alloc&) {
            if (!o.managed_budget || o.workload != Workload::thread) throw;
            p = defaults;
            p.calibration_incomplete = true;
        }
        if (run_trials) p.timings.calibration_ns = elapsed(trial_start);
        if (p.calibration_incomplete) {
            detail::tune_shapes(o, p, executor.get(), true);
            if (caching) p.cache = CacheStatus::unavailable;
        } else if (caching) {
            const auto save_start = clock::now();
            p.cache = detail::save_samples(o, p) ? CacheStatus::written : CacheStatus::unavailable;
            p.timings.cache_save_ns = elapsed(save_start);
        }
    } else detail::tune_shapes(o, p, executor.get(), true);

    const auto numeric_start = clock::now();
    if (automatic && !o.cache_directory.empty() && o.pool_policy != PoolPolicy::required)
        numeric_files_ = std::make_shared<detail::NumericFiles>();
    for (const auto& shape : o.numeric)
        p.numeric.push_back(NumericPlan(o, p, shape, numeric_files_.get()));
    if (!o.numeric.empty() || numeric_files_) p.timings.numeric_ns = elapsed(numeric_start);

    if (o.workload == Workload::frames && p.pool && !pool) {
        try { reserve(); }
        catch (const std::bad_alloc&) {
            if (!o.managed_budget) throw;
            p.pool.reset();
            p.frame_skipped = true;
        }
    }
    p.reserved_payload_bytes = sum(p.pool ? product(p.pool->limit, p.pool->bytes) : 0,
                                   product(p.request_slots, bulk::detail::request_bytes));
    pool_ = std::move(pool);
    batch_workspace_ = std::move(batch_workspace);
    executor_ = std::move(executor);
    p.timings.total_ns = elapsed(start);
    return plan_.emplace(std::move(p));
}

const RuntimePlan& Runtime::plan() const {
    if (!plan_) throw std::logic_error("initialize AXON runtime first");
    return *plan_;
}

std::int32_t Runtime::fill_forward(const axon_i64_view* input, const std::int64_t* seed,
    std::uint64_t seed_count, std::int64_t* output, std::uint64_t output_count) const {
    const auto& p = plan();
    const auto code = math::validate(input, seed, seed_count, output, output_count);
    if (code) return code;
    return math::fill_forward(detail::select_kernel(p, *input, seed != nullptr),
                              input, seed, seed_count, output, output_count);
}

std::expected<bulk::Frame, status> Runtime::try_frame(
    std::size_t bytes, const bulk::Producer& fill) const {
    if (!plan_ || options_.workload != Workload::frames || !fill || !bytes ||
        bytes > options_.frame_bytes) return std::unexpected(status::invalid);
    if (pool_) return pool_->try_frame(bytes, fill);
    if (options_.managed_budget) {
        try { return bulk::Frame::produce(bytes, false, fill, options_.managed_budget); }
        catch (const bulk::Frame::Exhausted&) { return std::unexpected(status::busy); }
    }
    std::vector<std::byte> data(bytes);
    fill(data);
    return bulk::Frame(std::move(data));
}

std::optional<memory::PoolStats> Runtime::pool_stats() const {
    if (!pool_) return {};
    return pool_->stats();
}

bulk::Config detail::thread_config(const RuntimeOptions& o, const RuntimePlan& p, std::string target) {
    bulk::Config c;
    c.target = std::move(target);
    c.max_bytes = c.inline_bytes = o.frame_bytes;
    c.queue_slots = p.queue_slots;
    c.managed_budget = o.managed_budget;
    c.realtime = p.realtime;
    c.peer_cpu = p.peer_cpu;
    c.cpu_lease = p.cpu_lease;
    if (p.pool) {
        c.frame_pool.push_back(*p.pool);
        c.local_frame_pool = o.local_frame_pool;
    }
    c.request_slots = p.request_slots;
    bulk::detail::check_thread(c);
    return c;
}

bulk::Config Runtime::thread_config(std::string target) const {
    if (options_.workload != Workload::thread)
        throw std::invalid_argument("thread profile requires a thread Peer");
    const auto& p = plan();
    auto c = detail::thread_config(options_, p, std::move(target));
    if (options_.optimization == Optimization::automatic || options_.pool_policy == PoolPolicy::required)
        check_placement(p);
    bulk::detail::check_storage(c);
    return c;
}

#ifdef AXON_HAS_BULK
bulk::Config Runtime::network_config(bulk::Config c, std::size_t independent_requests) const {
    const auto& p = plan();
    if (!independent_requests || c.transport != bulk::Transport::grpc || !c.rdma_pool.empty())
        throw std::invalid_argument("network_config requires a gRPC Peer and a positive request count");
    if (options_.managed_budget) {
        if (c.managed_budget && c.managed_budget != options_.managed_budget)
            throw std::invalid_argument("conflicting managed budgets");
        c.managed_budget = options_.managed_budget;
    }
    if (!c.rpc_channels && options_.optimization == Optimization::automatic) {
        const std::size_t ceiling = p.realtime || c.peer_cpu ? 1 :
            p.profile == Profile::throughput ? bulk::detail::max_channels :
            p.profile == Profile::balanced ? 2 : 1;
        c.rpc_channels = std::min({independent_requests, ceiling, p.cpu_limit,
            c.queue_slots.value_or(bulk::detail::max_pending),
            c.request_slots ? c.request_slots : bulk::detail::max_pending});
    }
    bulk::validate(c);
    return c;
}
#endif

void Runtime::apply(bulk::Config& config) const {
    const auto& p = plan();
    auto c = config;
    if (options_.workload != Workload::thread || c.transport != bulk::Transport::thread)
        throw std::invalid_argument("thread profile requires a thread Peer");
    if (options_.managed_budget) {
        if (c.managed_budget && c.managed_budget != options_.managed_budget)
            throw std::invalid_argument("conflicting managed budgets");
        c.managed_budget = options_.managed_budget;
    }
    if (p.realtime) {
        if (c.realtime && *c.realtime != *p.realtime)
            throw std::invalid_argument("conflicting realtime settings");
        c.realtime = p.realtime;
    }
    if (!p.execution_cpus.empty()) {
        if ((c.peer_cpu && c.peer_cpu != p.peer_cpu) || (c.cpu_lease && c.cpu_lease != p.cpu_lease))
            throw std::invalid_argument("conflicting worker CPU reservation");
        c.cpu_lease = p.cpu_lease;
    }
    const bool required = options_.pool_policy == PoolPolicy::required;
    if (!required && (options_.optimization == Optimization::manual || c.peer_cpu ||
                      !c.frame_pool.empty() || c.local_frame_pool || c.request_slots)) {
        // Explicit settings suppress automatic pool and CPU selection.
        bulk::detail::check_storage(c);
        if (!p.execution_cpus.empty()) c.peer_cpu = p.peer_cpu;
        config = std::move(c);
        return;
    }
    if (required) {
        if (c.peer_cpu && std::ranges::find(p.hardware.cpus, *c.peer_cpu) == p.hardware.cpus.end())
            throw std::invalid_argument("Peer CPU outside calibrated mask");
        if ((c.request_slots && c.request_slots != p.request_slots) ||
            (c.queue_slots && *c.queue_slots != p.queue_slots) ||
            (c.local_frame_pool && !options_.local_frame_pool))
            throw std::invalid_argument("Peer slots or ownership conflict with required pools");
        if (!c.frame_pool.empty()) {
            const auto& spec = c.frame_pool.front();
            if (c.frame_pool.size() != 1 || spec.bytes != p.pool->bytes ||
                spec.initial != p.pool->initial || spec.limit != p.pool->limit ||
                c.local_frame_pool != options_.local_frame_pool)
                throw std::invalid_argument("Peer frame pool conflicts with required pool");
        }
    }
    if (c.queue_slots && *c.queue_slots != p.queue_slots)
        throw std::invalid_argument("Peer queue must match the calibrated queue_slots");
    if (c.max_bytes != options_.frame_bytes)
        throw std::invalid_argument("Peer max_bytes must match calibrated frame_bytes");
    check_placement(p);
    if (p.pool && c.frame_pool.empty()) {
        c.frame_pool.push_back(*p.pool);
        c.local_frame_pool = options_.local_frame_pool;
    }
    c.request_slots = p.request_slots;
    c.queue_slots = p.queue_slots;
    if (!c.peer_cpu) c.peer_cpu = p.peer_cpu;
    bulk::detail::check_storage(c);
    config = std::move(c);
}
}  // namespace axon
