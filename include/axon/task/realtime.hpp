#pragma once

#include <sched.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace axon::task {

enum class Scheduler { normal, fifo, rr };

// No process-wide scheduler, affinity or memory-locking changes. Enabling
// this policy on a LocalPeer requires fixed frame and completion pools.
struct RealtimeOptions {
    Scheduler scheduler = Scheduler::normal;
    int priority = 0;
    std::size_t stack_prefault_bytes = 0;
    bool lock_stack = false;
    bool lock_pools = false;
    bool require_rt_kernel = false;
    bool spsc = false;
    bool lock_queue = false; // Only SPSC slots have a dedicated mapping.
    bool operator==(const RealtimeOptions&) const = default;
};

// Scheduler and CPU fields report successful worker startup verification.
// A negative pinned_cpu indicates the inherited CPU mask was left intact.
// Expired/cancelled include submission rejections. late_replies counts
// responses that crossed the deadline while the handler was running.
struct RealtimeStats {
    bool enabled{};
    int pinned_cpu = -1;
    RealtimeOptions options{};
    std::uint64_t submitted{}, completed{}, busy{}, wrong_producer{};
    std::uint64_t expired{}, cancelled{}, late_replies{};
    std::uint64_t max_queue_ns{}, max_dispatch_ns{};
    std::uint64_t queue_full{}, request_exhausted{};
};

[[nodiscard]] inline bool realtime_kernel() noexcept {
    auto* file = std::fopen("/sys/kernel/realtime", "re");
    if (!file) return false;
    const bool rt = std::fgetc(file) == '1';
    std::fclose(file);
    return rt;
}

namespace detail {
inline int scheduler_policy(Scheduler scheduler) {
    switch (scheduler) {
        case Scheduler::normal: return SCHED_OTHER;
        case Scheduler::fifo: return SCHED_FIFO;
        case Scheduler::rr: return SCHED_RR;
    }
    throw std::invalid_argument("invalid worker scheduler");
}
} // namespace detail

inline void validate_realtime(const RealtimeOptions& options) {
    const auto policy = detail::scheduler_policy(options.scheduler);
    const auto lo = sched_get_priority_min(policy), hi = sched_get_priority_max(policy);
    if (lo < 0 || hi < 0 || options.priority < lo || options.priority > hi)
        throw std::invalid_argument("worker priority outside scheduler range");
    if (options.lock_stack && !options.stack_prefault_bytes)
        throw std::invalid_argument("lock_stack requires stack_prefault_bytes");
    if (options.lock_queue && !options.spsc)
        throw std::invalid_argument("lock_queue requires a dedicated SPSC queue");
    if (options.require_rt_kernel && !realtime_kernel())
        throw std::runtime_error("PREEMPT_RT kernel required but not detected");
}

} // namespace axon::task
