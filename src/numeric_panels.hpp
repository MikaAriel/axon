#pragma once
#include "numeric_kernel.hpp"
#include <algorithm>

namespace axon::detail {
// Default snapshots keep compact K-by-width stripes. The optional padded
// snapshot instead stores full rows. Live packing always uses one stripe.
enum class PanelMode { direct, live, snapshot };
struct PanelLayout {
    std::size_t width{}, depth{};
    PanelMode mode{};
    void* buffer{};
    std::size_t pitch{};  // Elements between full rows, zero for compact stripes.
    unsigned prefetch{};  // Distance in K rows, zero disables software prefetch.
    std::size_t bytes(const axon_numeric_options& o) const noexcept {
        if (mode == PanelMode::direct) return 0;
        return (o.precision / 8) * o.k * (mode == PanelMode::snapshot ? (pitch ? pitch : o.n) : width);
    }
    template<class T>
    void snapshot(const axon_numeric_options& o, const T* b) const noexcept {
        auto* dest = static_cast<T*>(buffer);
        if (pitch) {
            for (std::size_t p = 0; p < o.k; ++p) {
                auto* row = dest + p * pitch;
                std::copy_n(b + p * o.ldb, o.n, row);
                std::fill(row + o.n, row + pitch, T{});
            }
            return;
        }
        for (std::size_t j = 0; j < o.n; j += width) {
            const auto count = std::min<std::size_t>(width, o.n - j);
            for (std::size_t p = 0; p < o.k; ++p)
                std::copy_n(b + p * o.ldb + j, count, dest + j * o.k + p * count);
        }
    }
};

// Shape validity is checked by the binder. Width is a multiple of a full
// two-packet tile except when there is only one stripe. Limit stripe footprint
// to a fraction of L2 and the active K slice to half of L1.
inline PanelLayout panel_layout(const axon_numeric_options& o, std::size_t l1,
                                std::size_t l2, PanelMode mode) noexcept {
    const auto unit = o.precision / 8;
    const auto budget = std::clamp<std::size_t>(l2 ? l2 / 4 : 65536, 8192, 262144);
    std::size_t width = 256 / unit;
    while (width > 64 / unit && o.k > budget / (unit * width)) width /= 2;
    width = std::min<std::size_t>(width, o.n);
    const auto depth = std::clamp<std::size_t>((l1 ? l1 / 2 : 16384) / (unit * width), 16, 256);
    return {width, std::min<std::size_t>(depth, o.k), mode};
}

// Private DSO bridge. A bound kernel receives a validated PanelLayout as
// its table and is never exposed as a public, user-selectable ISA ID.
extern "C" bool axon_bind_panel_kernel(const axon_numeric_options&, unsigned rows,
                                      PanelMode, NumericKernel&, std::size_t, std::size_t) noexcept;
inline NumericKernel panel_kernel(const axon_numeric_options& o, unsigned rows, PanelMode mode) noexcept {
    NumericKernel result;
    if (!axon_bind_panel_kernel(o, rows, mode, result, sizeof(result), sizeof(PanelLayout))) return {};
    return result;
}
} // namespace axon::detail
