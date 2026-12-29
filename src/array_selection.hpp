#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

namespace axon::detail {
struct DeviceSample {
    std::uint64_t execution_ns{}, consumed_ns{};
};

// Private, packed host output. Poison before running so that two incomplete
// writers cannot pass by leaving the same values from a previous trial.
template<class T>
DeviceSample measure_device_call(std::span<T> out, auto run) {
    using namespace std::chrono;
    std::ranges::fill(out, std::numeric_limits<T>::quiet_NaN());
    const auto start = steady_clock::now();
    run();
    const auto done = steady_clock::now();
    double sum = 0;
    for (T x : out) sum += x;
    [[maybe_unused]] volatile double consumed = sum;
    const auto end = steady_clock::now();
    return {static_cast<std::uint64_t>(duration_cast<nanoseconds>(done-start).count()),
            static_cast<std::uint64_t>(duration_cast<nanoseconds>(end-start).count())};
}

// The timed consumer is not a correctness test. Check every scalar separately,
// including both components of a complex output, outside the measured interval.
template<class T>
bool device_results_match(std::span<const T> cpu, std::span<const T> gpu) {
    if (cpu.size() != gpu.size()) return false;
    constexpr double eps = sizeof(T)==4 ? 2e-4 : 1e-10;
    for (std::size_t i=0; i<cpu.size(); ++i)
        if (!std::isfinite(cpu[i]) || !std::isfinite(gpu[i]) ||
            std::abs(cpu[i]-gpu[i]) > eps*(1+std::abs(cpu[i]))) return false;
    return true;
}

// Every sample is one synchronous call, including lane contention, staging,
// transfers, completion and an FP64 host reduction. Live feedback observes
// only execution, so keep that interval separate from the placement score.
struct DeviceTiming {
    std::uint64_t setup_ns{}, first_ns{}, steady_ns{}, execution_ns{};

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

// A new placement must win in both windows. Keep an incumbent on conflicting
// measurements. The initial control is CPU if there is no incumbent.
inline int confirm_device(int proposed, int validation, int previous) noexcept {
    return proposed==validation ? proposed : previous>=0 ? previous : -1;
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
