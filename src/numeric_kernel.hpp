#pragma once

#include <axon/numeric.h>
#include <array>
#include <cstddef>

namespace axon::detail {

// Private math/runtime bridge. The returned pointers belong to the DSO and
// must never be serialized. run is called only after validating the shape,
// extents, alignment and aliases, on buffers kept alive for the entire call.
struct NumericKernel {
    const char* name{"invalid"};
    const char* permutation{"none"};
    bool fused{};
    void (*run)(const axon_numeric_options&, const void* table, const void* a,
                const void* b, void* out) noexcept{};
};

extern "C" bool axon_bind_matmul_kernel_v1(const axon_numeric_options&, NumericKernel&,
                                           std::size_t size) noexcept;
extern "C" bool axon_bind_fft_kernel_v1(const axon_numeric_options&, NumericKernel&,
                                        std::size_t size) noexcept;

inline NumericKernel bind_numeric_kernel(const axon_numeric_options& shape) noexcept {
    NumericKernel result;
    const auto bind = shape.op == AXON_NUMERIC_MATMUL ?
        axon_bind_matmul_kernel_v1 : axon_bind_fft_kernel_v1;
    if (!bind(shape, result, sizeof(result))) return {};
    return result;
}

// Eligible only when the default GEMV uses the same unpeeled FMA tree.
extern "C" bool axon_bind_gemv_pairs_kernel(const axon_numeric_options&, NumericKernel&,
                                             std::size_t size) noexcept;
inline NumericKernel gemv_pairs_kernel(const axon_numeric_options& shape) noexcept {
    NumericKernel result;
    if (!axon_bind_gemv_pairs_kernel(shape, result, sizeof(result))) return {};
    return result;
}

// Private probe for measured GEMM candidates. The binder runs at the
// portable baseline and rejects unsupported hosts before returning code.
extern "C" const char* axon_bind_avx512_kernel(const axon_numeric_options&, unsigned rows,
                                               NumericKernel&, std::size_t size) noexcept;
inline NumericKernel avx512_kernel(const axon_numeric_options& shape, unsigned rows,
                                   const char** reason = nullptr) noexcept {
    NumericKernel result;
    const auto* why = axon_bind_avx512_kernel(shape, rows, result, sizeof(result));
    if (reason) *reason = why;
    return result;
}

// Experiments have no public kernel ID. Only the tuner can promote one to
// a prepared plan, after checking it against the normal implementation.
struct KernelTrials {
    // Scalar comparison, three AVX-512 row tiles, two direct panels and
    // one packed panel. Other architectures only populate their own slots.
    static constexpr unsigned capacity = 7;
    std::array<NumericKernel, capacity> entries{};
    unsigned count{};
};

extern "C" bool axon_matmul_trials_v1(const axon_numeric_options&, KernelTrials&, std::size_t) noexcept;
extern "C" bool axon_fft_trials_v1(const axon_numeric_options&, KernelTrials&, std::size_t) noexcept;
// Benchmark-only split of the scalar complex transform. The caller times
// each phase in order on one buffer, without clock reads in any hot path.
struct FftPhases {
    using Run = void (*)(void*, const void*, std::size_t) noexcept;
    Run permutation{}, butterflies{}, normalization{};
};
extern "C" bool axon_fft_phases_v1(const axon_numeric_options&, FftPhases&, std::size_t) noexcept;

inline KernelTrials scalar_trials(const axon_numeric_options& shape) noexcept {
    KernelTrials result{};
    const auto bind = shape.op == AXON_NUMERIC_MATMUL ? axon_matmul_trials_v1 : axon_fft_trials_v1;
    if (!bind(shape, result, sizeof(result))) return {};
    return result;
}
} // namespace axon::detail
