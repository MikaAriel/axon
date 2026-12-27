#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>

namespace axon::detail {
// Every sample is one synchronous call, including lane contention, staging,
// device transfers and completion. Account for a cold upload exactly once.
struct DeviceTiming {
    std::uint64_t setup_ns{}, first_ns{}, steady_ns{};

    long double cost(std::uint64_t calls) const noexcept {
        const auto extra = std::max(first_ns, steady_ns) - steady_ns;
        return steady_ns + (static_cast<long double>(setup_ns) + extra) /
                           std::max<std::uint64_t>(1, calls);
    }
};

inline int select_device(int ordinal, const DeviceTiming& cpu, const DeviceTiming& gpu,
                         std::uint64_t calls, int previous = -2) noexcept {
    const auto host = cpu.cost(calls), device = gpu.cost(calls);
    // Keep a measured incumbent unless switching saves at least 20%.
    if (previous == -1) return device < host && 5*device <= 4*host ? ordinal : -1;
    if (previous == ordinal) return host < device && 5*host <= 4*device ? -1 : ordinal;
    return device < host ? ordinal : -1;
}

// Shared only by plans made from the same measurement. An old plan can keep
// running without affecting its successor's feedback or changing its device.
struct DeviceFeedback {
    using Clock = std::chrono::steady_clock;
    const Clock::time_point measured;
    const long double slow_ns;
    std::atomic<unsigned> streak{};

    DeviceFeedback(Clock::time_point now, std::uint64_t steady, long double alternate)
        : measured(now), slow_ns(std::max(1.5L * steady, alternate)) {}

    void observe(std::uint64_t ns) noexcept {
        unsigned n = streak.load(std::memory_order_relaxed);
        // Latch sustained pressure until the next comparison. A single late
        // sample (e.g. preemption) must not force a different placement.
        while (n < 3 && (n || ns > slow_ns) &&
               !streak.compare_exchange_weak(n, ns > slow_ns ? n+1 : 0,
                                             std::memory_order_relaxed)) {}
    }
    bool due(Clock::time_point now) const noexcept {
        using namespace std::chrono;
        return now - measured >= seconds(30) ||
               (now - measured >= seconds(1) && streak.load(std::memory_order_relaxed) >= 3);
    }
};
} // namespace axon::detail
