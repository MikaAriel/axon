#pragma once
#include <axon/numeric.hpp>
#include <climits>
#include <span>
#include <string_view>

namespace axon::detail {
inline unsigned numeric_provider(std::string_view value) {
    if (value == "auto") return AXON_NUMERIC_AUTO;
    if (value == "axon") return AXON_NUMERIC_AXON;
    if (value == "openblas") return AXON_NUMERIC_OPENBLAS;
    if (value == "onemkl") return AXON_NUMERIC_ONEMKL;
    throw std::invalid_argument("unknown numeric provider");
}

inline unsigned numeric_operation(std::string_view value) {
    if (value == "matmul") return AXON_NUMERIC_MATMUL;
    if (value == "fft") return AXON_NUMERIC_FFT;
    if (value == "ifft") return AXON_NUMERIC_IFFT;
    if (value == "rfft") return AXON_NUMERIC_RFFT;
    if (value == "irfft") return AXON_NUMERIC_IRFFT;
    throw std::invalid_argument("unknown numeric operation");
}

inline unsigned numeric_precision(std::string_view value) {
    if (value == "f32") return 32;
    if (value == "f64") return 64;
    throw std::invalid_argument("expected f32 or f64");
}

// This setting applies to explicit oneMKL products only, even in a mixed
// list containing auto-selected operations and oneMKL FFTs.
inline void set_vendor_threads(std::span<NumericOptions> shapes, std::uint32_t threads) {
    if (!threads || threads > INT_MAX)
        throw std::invalid_argument("vendor_threads must fit a positive signed int");
    bool matched = false;
    for (auto& shape : shapes) {
        if (shape.op != AXON_NUMERIC_MATMUL || shape.provider != AXON_NUMERIC_ONEMKL) continue;
        shape.vendor_threads = threads;
        matched = true;
    }
    if (threads > 1 && !matched)
        throw std::invalid_argument("vendor_threads > 1 requires an explicit oneMKL matmul shape");
}
} // namespace axon::detail
