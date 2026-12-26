#pragma once

#include <axon/numeric.h>
#include <cstddef>

namespace axon::detail {

// Private math/runtime bridge. The returned pointers belong to the DSO and
// must never be serialized. run is called only after validating the shape,
// extents, alignment and aliases, on buffers kept alive for the entire call.
struct NumericKernel {
    const char* name{"invalid"};
    const char* permutation{"none"};
    bool fused{};
    void (*run)(const axon_numeric_options_v1&, const void* table, const void* a,
                const void* b, void* out) noexcept{};
};

extern "C" bool axon_bind_matmul_kernel_v1(const axon_numeric_options_v1&, NumericKernel&,
                                           std::size_t size) noexcept;
extern "C" bool axon_bind_fft_kernel_v1(const axon_numeric_options_v1&, NumericKernel&,
                                        std::size_t size) noexcept;

inline NumericKernel bind_numeric_kernel(const axon_numeric_options_v1& shape) noexcept {
    NumericKernel result;
    const auto bind = shape.op == AXON_NUMERIC_MATMUL ?
        axon_bind_matmul_kernel_v1 : axon_bind_fft_kernel_v1;
    if (!bind(shape, result, sizeof(result))) return {};
    return result;
}
} // namespace axon::detail
