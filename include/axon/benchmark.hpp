#pragma once

#include "math/kernel.hpp"

#include <cstddef>
#include <cstdint>

namespace axon::benchmark {

// Median and p95 of batch averages, expressed in ns per operation.
struct Samples {
    std::uint64_t base_median_ns{}, base_p95_ns{}, candidate_median_ns{}, candidate_p95_ns{};
    unsigned wins{}, pairs{}, ties{};
    bool operator==(const Samples&) const = default;
};

// Local, bounded calibration only. These calls allocate their own scratch space.
// Baseline vs supplied kernel for one 8-row fill, 1..4096 columns.
[[nodiscard]] Samples measure_math(math::Kernel candidate, std::size_t columns);
// Heap vs fixed pool per frame. 1..65536 bytes, 1..64 concurrently held,
// at most 1 MiB of aligned pool payload.
[[nodiscard]] Samples measure_frames(std::size_t bytes, std::size_t simultaneous, bool local = false);

}  // namespace axon::benchmark
