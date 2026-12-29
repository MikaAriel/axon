#pragma once

#include <axon/abi/operators.h>
#include <cstdint>

namespace axon::detail {

struct PackedShape {
    std::uint64_t rows{}, cols{};
    bool operator==(const PackedShape&) const = default;
};

inline bool packed_op(unsigned op) noexcept {
    return op>=AXON_OP_RESHAPE && op<=AXON_OP_GROUP_SUM;
}

// Used by the AXIR reader, direct CUDA calls and OperatorChain. A missing
// operand is {0,0}. An empty result denotes a rejected shape or parameter.
inline PackedShape packed_shape(const axon_operator_node_v1& n, PackedShape a,
                                PackedShape b, PackedShape c) noexcept {
    constexpr std::uint64_t limit=1u<<28;
    auto fits=[](PackedShape s) { return s.cols && s.rows && s.rows<=limit/s.cols; };
    const std::uint64_t k=n.batches;
    if (!fits(a) || !k || k>limit || n.epsilon!=1e-5) return {};
    const bool slice=n.op==AXON_OP_SLICE_COLS || n.op==AXON_OP_SLICE_ROWS;
    if (!slice && n.scale!=1) return {};
    if (n.op==AXON_OP_WHERE_COLS) {
        if (k!=1 || b!=a || c!=PackedShape{1,a.cols}) return {};
        return a;
    }
    if (c!=PackedShape{}) return {};
    if (n.op==AXON_OP_BROADCAST_MUL || n.op==AXON_OP_BROADCAST_ADD) {
        if (!fits(b) || (b.cols!=1 && b.cols!=a.cols) || a.rows%(b.rows*k)) return {};
        return a;
    }
    if (b!=PackedShape{}) return {};
    switch (n.op) {
    case AXON_OP_RESHAPE:
        if ((a.rows*a.cols)%k) return {};
        return {a.rows*a.cols/k,k};
    case AXON_OP_SLICE_COLS: case AXON_OP_SLICE_ROWS: {
        const bool cols=n.op==AXON_OP_SLICE_COLS;
        const auto length=cols ? a.cols : a.rows;
        // Establish finite nonnegative bounds before converting the offset.
        if (k>length || !(n.scale>=0 && n.scale<=length-k) ||
            n.scale!=std::uint64_t(n.scale)) return {};
        return cols ? PackedShape{a.rows,k} : PackedShape{k,a.cols};
    }
    case AXON_OP_REPEAT_ROWS:
        if (a.rows*a.cols>limit/k) return {};
        return {a.rows*k,a.cols};
    case AXON_OP_BATCH_TRANSPOSE:
        if (a.rows%k) return {};
        return {k*a.cols,a.rows/k};
    case AXON_OP_SWAP_GROUPS:
        if (a.rows%k) return {};
        return a;
    case AXON_OP_GROUP_SUM:
        if (a.rows%k) return {};
        return {a.rows/k,a.cols};
    default: return {};
    }
}

} // namespace axon::detail
