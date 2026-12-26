#pragma once
#include <axon/numeric.hpp>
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
} // namespace axon::detail
