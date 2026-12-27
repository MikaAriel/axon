#pragma once

#include <axon/array.hpp>
#include <stdexcept>

namespace axon::detail {

// The capacity belongs to an internal packed allocation. Recycle its base
// address only after the last consumer, without extending any public slice.
inline bool region_fits(const ArrayDescriptor& capacity, const ArrayDescriptor& request) {
    if (capacity.device != request.device || capacity.precision != request.precision ||
        capacity.complex_data != request.complex_data || capacity.stride != capacity.columns ||
        request.stride != request.columns || !request.rows || !request.columns ||
        (request.precision != 32 && request.precision != 64) || request.complex_data > 1)
        return false;
    const auto item = (request.precision / 8) * (1 + request.complex_data);
    return request.rows <= capacity.bytes / item / request.columns;
}

struct ArrayRegion {
    static Array view(const Array& base, ArrayDescriptor d) {
        if (!region_fits(base.desc_, d)) throw std::invalid_argument("invalid graph workspace view");
        d.data = base.desc_.data;
        d.bytes = d.rows * d.columns * (d.precision / 8) * (1 + d.complex_data);
        d.writable = 1;
        return Array(base.storage_, d);
    }
};

} // namespace axon::detail
