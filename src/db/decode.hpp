#pragma once

#include <axon/db/batch_view.hpp>
#include <axon/db/trace.hpp>
#include <cmath>
#include <limits>

namespace axon::db::detail {

[[noreturn]] inline void invalid_batch(const char* message) {
    throw Error(message, {}, ErrorCode::invalid);
}

inline void check_read_deadline() {
    auto due = trace::deadline();
    if (due != std::chrono::steady_clock::time_point::max() &&
        std::chrono::steady_clock::now() >= due)
        throw Error("database read deadline expired", {}, ErrorCode::timeout);
}

inline float feature(double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
        invalid_batch("nonfinite or out-of-range FP32 feature");
    return static_cast<float>(value);
}

} // namespace axon::db::detail
