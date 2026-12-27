#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>

namespace axon::counters {

struct Reading {
    std::string_view event;
    std::optional<std::uint64_t> raw;
    std::uint64_t enabled_ns{}, running_ns{};
    int error{};  // errno, or zero when disabled or never scheduled

    [[nodiscard]] std::string_view status() const noexcept;
    // Estimated count for the whole interval under PMU multiplexing.
    [[nodiscard]] std::optional<long double> scaled() const noexcept;
};

struct Report {
    std::uint64_t elapsed_ns{};
    std::array<Reading, 6> events{};
};

// Call work once on this thread, even if no PMU event can be opened.
// Only user-space execution on this thread is counted. Events are scheduled
// independently. Wall time excludes event setup, enable, disable and readout.
// Passing false skips perf syscalls and returns a timing-only report.
[[nodiscard]] Report measure(const std::function<void()>& work, bool collect = true);

// Grouped pairs share an interval and fail together. Only events[0:2] are
// populated. Like measure(), this never falls back to counting kernel work.
enum class Pair { cpu, cache, l1d };
[[nodiscard]] Report measure_group(const std::function<void()>& work, Pair pair);

namespace detail {
// Linux non-group read format: count, time_enabled, time_running.
[[nodiscard]] Reading decode(std::string_view event, std::span<const std::uint64_t> record,
                             int error = 0) noexcept;
// Linux group read format: nr, time_enabled, time_running, first, second.
[[nodiscard]] std::array<Reading, 2> decode_group(Pair, std::span<const std::uint64_t> record,
                                                 int error = 0) noexcept;
}

}  // namespace axon::counters
