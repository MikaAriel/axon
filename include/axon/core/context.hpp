#pragma once

#include <chrono>
#include <stop_token>

namespace axon {

using clock = std::chrono::steady_clock;
struct context {
    clock::time_point deadline;
    std::stop_token stop{};
};

}  // namespace axon
