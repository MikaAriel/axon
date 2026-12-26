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

namespace detail {
// Linux non-group read format: count, time_enabled, time_running.
[[nodiscard]] Reading decode(std::string_view event, std::span<const std::uint64_t> record,
                             int error = 0) noexcept;
}

}  // namespace axon::counters
