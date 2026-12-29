#pragma once

#include <axon/core/result.hpp>
#include <cstdint>
#include <initializer_list>

namespace axon::inference::detail {

// Each scheduled arrival is observed once, even when the producer misses
// the opportunity. The caller increments skipped or submitted directly.
struct ArrivalStats {
    std::uint64_t offered{}, submitted{}, delivered{}, on_time{};
    std::uint64_t busy{}, denied{}, skipped{}, expired{}, late{}, uncertain{}, errors{};
    std::uint64_t worker_late{}, producer_late{}, max_producer_lag_ns{}, within_window{};

    constexpr void observe(std::uint64_t lag_ns) noexcept {
        ++offered;
        if (lag_ns) ++producer_late;
        if (lag_ns>max_producer_lag_ns) max_producer_lag_ns=lag_ns;
    }

    constexpr void reject(status reason) noexcept {
        switch (reason) {
        case status::busy: ++busy; break;
        case status::denied: ++denied; break;
        case status::expired: ++expired; break;
        default: ++errors; break;
        }
    }

    constexpr void complete(bool ok, status error, bool unknown, bool worker_was_late,
                            bool consumption_late, bool within_horizon) noexcept {
        ++completed_;
        if (worker_was_late) ++worker_late;
        if (unknown) ++uncertain;
        else if (!ok) {
            if (error==status::expired) ++expired;
            else ++errors;
        } else {
            ++delivered;
            if (consumption_late || worker_was_late) ++late;
            else ++on_time;
            if (within_horizon) ++within_window;
        }
    }

    // Check after draining all admitted tickets. The error and expiry
    // buckets can include either a rejected offer or a failed completion.
    [[nodiscard]] constexpr bool balanced() const noexcept {
        auto left=offered;
        for (auto count:{busy,denied,skipped,delivered,expired,uncertain,errors}) {
            if (count>left) return false;
            left-=count;
        }
        return !left && submitted==completed_ && submitted<=offered-busy-denied-skipped &&
               delivered+uncertain<=submitted && on_time<=delivered && late==delivered-on_time &&
               within_window<=delivered && worker_late<=submitted-on_time &&
               producer_late<=offered && bool(producer_late)==bool(max_producer_lag_ns);
    }

    // Integer deliveries per second. The bounded replay count fits the
    // numerator. Dividing first avoids multiplying an arbitrary target rate.
    [[nodiscard]] constexpr bool meets_rate(std::uint64_t minimum, std::uint64_t horizon_ns) const noexcept {
        return horizon_ns && horizon_ns<=INT64_MAX && within_window<=65536 &&
               minimum<=within_window*1'000'000'000ULL/horizon_ns;
    }

private:
    std::uint64_t completed_{};
};

} // namespace axon::inference::detail
