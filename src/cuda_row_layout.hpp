#pragma once
#include <axon/abi/operators.h>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace axon::detail {

// Keep the packed operator mask separate from GEMM/GEMV candidates (4, 8).
inline constexpr unsigned fused_pool_mask = 16u | 32u | 64u;
inline constexpr unsigned pool_mask = 1u | fused_pool_mask;
inline constexpr unsigned compact_mask = 1024u;
inline constexpr unsigned warp_rows_mask = 2048u;
inline constexpr unsigned fp32_moments_mask = 8192u;
inline constexpr unsigned row_mask = pool_mask | 2u | 128u | 256u | 512u | compact_mask |
                                     warp_rows_mask | 4096u | fp32_moments_mask;

inline constexpr const char* warp_kernel(unsigned flags, unsigned precision, unsigned op,
                                         std::uint64_t cols) noexcept {
    if (!(flags & warp_rows_mask) || precision!=32 || !cols || cols>32) return nullptr;
    switch (op) {
    case AXON_OP_SUM: return "warp_sum";
    case AXON_OP_SOFTMAX: return "warp_softmax";
    case AXON_OP_LAYER_NORM: return (flags & fp32_moments_mask) ? "warp_layer_norm_fp32" : "warp_layer_norm";
    default: return nullptr;
    }
}

// Use the same dispatch for the actual module lookup and plan diagnostics.
inline constexpr const char* compact_kernel(unsigned flags, unsigned precision, unsigned op) noexcept {
    if (!(flags & compact_mask) || precision!=32) return nullptr;
    switch (op) {
    case AXON_OP_ADD_BIAS: return "compact_add_bias";
    case AXON_OP_ADD: return "compact_add";
    case AXON_OP_MUL: return "compact_mul";
    case AXON_OP_SILU: return "compact_silu";
    case AXON_OP_SIGMOID: return "compact_sigmoid";
    case AXON_OP_SOFTPLUS: return "compact_softplus";
    case AXON_OP_RELU: return "compact_relu";
    case AXON_OP_TANH: return "compact_tanh";
    default: return nullptr;
    }
}

inline constexpr unsigned pool_tile_tokens(unsigned flags) noexcept {
    return (flags & 16u) ? 64u : (flags & 64u) ? 256u : 128u;
}

// Conventional partial sums follow a full matrix of weights. Fused tiles
// normalize in shared memory and only need the row maximum and denominator.
inline constexpr std::uint64_t pool_prefix(unsigned flags, std::uint64_t n) noexcept {
    return (flags & fused_pool_mask) ? 2 : n;
}

inline std::size_t pool_workspace(unsigned flags, std::uint64_t m, std::uint64_t n,
                                  std::uint64_t width, unsigned precision,
                                  std::size_t capacity) noexcept {
    if (!(flags & pool_mask) || !m || n < 512 || !width || width > 256 ||
        (precision != 32 && precision != 64)) return 0;
    const std::size_t unit = precision / 8;
    // Divide first. Even extremely long rows or grids must fit the CUDA
    // workspace before any dimensions are narrowed for the launches.
    const auto allowance = capacity / unit / m;
    const auto prefix = pool_prefix(flags,n);
    if (prefix > allowance) return 0;
    const auto tiles = (n - 1) / pool_tile_tokens(flags) + 1;
    if (tiles > (allowance - prefix) / width) return 0;
    return std::size_t(m * (prefix + tiles * width) * unit);
}

inline bool tiled_transpose(unsigned flags, std::uint64_t m, std::uint64_t n) noexcept {
    return (flags & 2u) && m >= 32 && n >= 32;
}

} // namespace axon::detail
