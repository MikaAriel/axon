#pragma once

#include "../core/context.hpp"

#include <time.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <expected>
#include <stdexcept>
#include <utility>

namespace axon::task {

struct PeriodicRelease {
    clock::time_point scheduled;
    clock::time_point resumed;  // After sleep, or entry to wait() if already due to spin.
    clock::time_point woke;     // After any spin, before dispatch to the caller.
    clock::time_point deadline;
    std::uint64_t skipped;  // Earlier periods missed since the previous wait.
};

namespace detail {
// Called only for 0 <= next <= woke and a positive period. The product
// never exceeds woke - next, including when a long suspension skips billions.
inline std::expected<PeriodicRelease, int> periodic_release(
    clock::time_point next, clock::duration period, clock::time_point resumed,
    clock::time_point woke) noexcept {
    const auto skipped = (woke - next) / period;
    const auto scheduled = next + skipped * period;
    if (scheduled > clock::time_point::max() - period)
        return std::unexpected(EOVERFLOW);
    return PeriodicRelease{scheduled, resumed, woke, scheduled + period,
                           static_cast<std::uint64_t>(skipped)};
}

inline void periodic_spin_hint() noexcept {
#if defined(__i386__) || defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || (defined(__arm__) && defined(__ARM_ARCH) && __ARM_ARCH >= 7)
    __asm__ __volatile__("yield");
#endif
}
}  // namespace detail

// Single caller, Linux steady_clock (CLOCK_MONOTONIC). Sleep to an absolute
// target on the original schedule. An optional spin guard trades CPU time
// and power for a smaller wake-up delay. It never changes scheduling policy.
class PeriodicTimer {
    clock::time_point next_;
    clock::duration period_, guard_;
public:
    PeriodicTimer(clock::time_point first, clock::duration period,
                  clock::duration spin_guard = {})
        : next_(first), period_(period), guard_(spin_guard) {
        if (first < clock::time_point{} || period <= clock::duration::zero() ||
            spin_guard < clock::duration::zero() || spin_guard >= period)
            throw std::invalid_argument("invalid periodic release, period or spin guard");
        if (first > clock::time_point::max() - period)
            throw std::overflow_error("periodic deadline overflow");
    }

    [[nodiscard]] clock::time_point next_release() const noexcept { return next_; }

    // Return only the latest due release. deadline is also the next release.
    // On failure return a positive errno without advancing the schedule.
    [[nodiscard]] std::expected<PeriodicRelease, int> wait() noexcept {
        if (next_ > clock::time_point::max() - period_)
            return std::unexpected(EOVERFLOW);
        auto now = clock::now();
        const auto sleep_until = next_ - guard_;
        if (now < sleep_until) {
            using namespace std::chrono;
            const auto absolute = sleep_until.time_since_epoch();
            const auto sec = duration_cast<seconds>(absolute);
            if (!std::in_range<time_t>(sec.count())) return std::unexpected(EOVERFLOW);
            const auto ns = duration_cast<nanoseconds>(absolute - sec);
            const timespec target{static_cast<time_t>(sec.count()), static_cast<long>(ns.count())};
            do {
                const int rc = ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &target, nullptr);
                if (rc && rc != EINTR) return std::unexpected(rc);
                now = clock::now();
            } while (now < sleep_until);
        }
        const auto resumed = now;
        while (now < next_) {
            detail::periodic_spin_hint();
            now = clock::now();
        }
        auto result = detail::periodic_release(next_, period_, resumed, now);
        if (result) next_ = result->deadline;
        return result;
    }
};
}  // namespace axon::task
