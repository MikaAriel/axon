#pragma once
#include <cstddef>
#include <cstdint>

namespace axon::detail {

// Keep the packed operator mask separate from GEMM/GEMV candidates (4, 8).
inline constexpr unsigned fused_pool_mask = 16u | 32u | 64u;
inline constexpr unsigned pool_mask = 1u | fused_pool_mask;
inline constexpr unsigned row_mask = pool_mask | 2u | 128u | 256u | 512u;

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
