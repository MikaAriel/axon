#pragma once

#include "../math.h"

#include <cstdint>

namespace axon::math {

using I64View = axon_i64_view;

// baseline uses the build's ordinary C++ implementation. The compiler may
// vectorize it using instructions already required by the target.
enum class Kernel { baseline, avx2, neon, mask };

// Default C ABI choice for contiguous columns. No calibration or allocation.
[[nodiscard]] Kernel preferred() noexcept;
// Both the library and the current execution environment must support it.
[[nodiscard]] bool supported(Kernel kernel) noexcept;

// Dispatch choice for a valid view. Unsupported kernels and invalid strides
// report "invalid". The returned string has static storage duration.
[[nodiscard]] const char* path(Kernel kernel, std::uint64_t col_stride_bytes) noexcept;

// Preflight one invocation without writing output. Callers still own the
// storage and must check for overlaps across independent requests.
[[nodiscard]] std::int32_t validate(
    const I64View* input, const std::int64_t* seed,
    std::uint64_t seed_count, std::int64_t* output, std::uint64_t output_count) noexcept;

// Same view, seed, output and validation contract as the C ABI. An unavailable
// or unknown kernel returns AXON_INTERNAL without touching the output.
// mask specializes a 40-byte column stride and uses the baseline elsewhere.
// All other noncontiguous layouts use the shared strided implementation.
[[nodiscard]] std::int32_t fill_forward(
    Kernel kernel, const I64View* input, const std::int64_t* seed,
    std::uint64_t seed_count, std::int64_t* output, std::uint64_t output_count) noexcept;

}  // namespace axon::math
