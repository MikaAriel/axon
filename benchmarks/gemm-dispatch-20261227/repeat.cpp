// Diagnostic only. Compare the same libaxon_math kernels, outside the Python call loop.
#include "numeric_kernel.hpp"
#include <cstdint>
#include <chrono>

extern "C" const char* measure_gemm(unsigned bits, unsigned rows, unsigned calls,
                                   const void* a, const void* b, void* c,
                                   std::uint64_t* elapsed) {
    axon_numeric_options shape = AXON_NUMERIC_OPTIONS_INIT;
    shape.op = AXON_NUMERIC_MATMUL;
    shape.precision = bits;
    shape.m = shape.n = shape.k = shape.lda = shape.ldb = 128;
    auto kernel = rows ? axon::detail::avx512_kernel(shape, rows)
                       : axon::detail::bind_numeric_kernel(shape);
    if (!kernel.run) return nullptr;
    const auto begin = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < calls; ++i)
        kernel.run(shape, nullptr, a, b, c);
    const auto end = std::chrono::steady_clock::now();
    *elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
    return kernel.name;
}
