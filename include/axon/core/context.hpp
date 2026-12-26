#pragma once

#include <chrono>
#include <stop_token>

namespace axon {

using clock = std::chrono::steady_clock;
struct context {
    clock::time_point deadline;
    std::stop_token stop{};

    // Nonpositive durations expire immediately. Avoid wrapping the deadline.
    [[nodiscard]] static context for_timeout(clock::duration timeout,
                                             std::stop_token token = {}) noexcept {
        const auto now = clock::now();
        if (timeout <= clock::duration::zero()) return {now, token};
        return {now > clock::time_point::max() - timeout ? clock::time_point::max() : now + timeout,
                token};
    }
};

}  // namespace axon
