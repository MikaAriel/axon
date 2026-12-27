#pragma once

#include "numeric_panels.hpp"
#include <axon/hardware.hpp>

#include <bit>
#include <cstdint>
#include <numeric>
#include <string_view>

namespace axon::detail {
struct PanelChoice {
    NumericKernel kernel{};
    PanelLayout layout{};
    unsigned rows{};
    const char* variant{"default"};
    // Estimate for one column of the original unpacked matrix. Zero means
    // the row pitch or hardware did not fit the simple set-index model.
    std::size_t sets_used{}, lines_per_set{};
    bool conflict{};
};

// Bind during preparation only. An unmeasured automatic request keeps the
// existing panel layout. A policy can request a specific candidate after
// checking the workload and amortized cost. Never silently substitute a
// different candidate for a stale measurement.
inline PanelChoice select_panel(const axon_numeric_options& o, const hardware::Profile& hw,
                                PanelMode mode, std::string_view variant,
                                std::size_t budget_bytes = SIZE_MAX,
                                const hardware::CacheGeometry& geometry = {}) noexcept {
    PanelChoice result;
    result.rows = variant == "tile3x16" ? 3 : variant == "tile6" ? 6 : 4;
    // The math DSO checks shape, product spans, CPU support and ABI before
    // any dimension is narrowed or used for byte arithmetic.
    result.kernel = panel_kernel(o, result.rows, mode);
    if (!result.kernel.run) return {};
    auto& layout = result.layout;
    layout = panel_layout(o, hw.l1d_bytes, hw.l2_bytes, mode);
    const std::size_t unit = o.precision / 8;
    if (variant == "tile3x16" || variant == "tile6") {
        if (mode != PanelMode::snapshot || o.m < result.rows || o.n < 16 || o.k < 16)
            return {};
        if (result.rows == 3 && (!hw.avx2 || !hw.fma)) return {};
        if (result.rows == 6 && !hw.avx2 && !hw.neon) return {};
        result.variant = result.rows == 3 ? "tile3x16" : "tile6";
        layout.width = 16;
        layout.depth = std::min<std::size_t>(128, o.k);
    } else if (variant == "padded") {
        const auto line = hw.line_bytes;
        if (mode != PanelMode::snapshot || line < unit || !std::has_single_bit(line))
            return {};
        // Round strictly up, including a full extra line for an already
        // aligned row. Validate storage for *all* rows including the last.
        const auto multiple = line / unit;
        layout.pitch = std::size_t(o.n) + (multiple - o.n % multiple);
        if (layout.pitch > PTRDIFF_MAX / unit / o.k) return {};
        result.variant = "padded";
    } else if (variant == "prefetch2" || variant == "prefetch4" || variant == "prefetch8") {
        if (!hw.avx2 && !hw.neon) return {};
        layout.prefetch = unsigned(variant.back() - '0');
        if (o.m < 4 || layout.depth <= layout.prefetch) return {};
        result.variant = layout.prefetch == 2 ? "prefetch2" :
                         layout.prefetch == 4 ? "prefetch4" : "prefetch8";
    } else if (variant != "default" && variant != "auto") {
        return {};
    }
    if (layout.bytes(o) > budget_bytes) return {};

    const auto line = geometry.l1d_line_bytes;
    const auto pitch = std::size_t(o.ldb) * unit;
    if (line && geometry.l1d_sets && geometry.l1d_ways && pitch % line == 0) {
        const auto period = geometry.l1d_sets / std::gcd(geometry.l1d_sets, pitch / line);
        const auto depth = std::min<std::size_t>(o.k, pitch >= 4096 ? 32 : 64);
        result.sets_used = std::min(depth, period);
        result.lines_per_set = 1 + (depth - 1) / result.sets_used;
        result.conflict = result.lines_per_set > geometry.l1d_ways;
    }
    return result;
}
} // namespace axon::detail
