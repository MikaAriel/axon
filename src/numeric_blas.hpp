#pragma once
// Include only after the provider's own CBLAS declarations.
#include "numeric_provider.hpp"
#include <axon/numeric.h>
#include <dlfcn.h>

namespace axon::detail {
template<auto Single, auto Double, auto VectorSingle, auto VectorDouble>
int gemm(std::uint32_t precision, int m, int n, int k, const void* a, int lda,
         const void* b, int ldb, void* out) noexcept {
    if (precision == 32) {
        if (n == 1) {
            // B is a column vector with one element per logical row.
            VectorSingle(CblasRowMajor, CblasNoTrans, m, k, 1.f,
                         static_cast<const float*>(a), lda, static_cast<const float*>(b), ldb,
                         0.f, static_cast<float*>(out), 1);
            return AXON_OK;
        }
        Single(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.f,
               static_cast<const float*>(a), lda, static_cast<const float*>(b), ldb,
               0.f, static_cast<float*>(out), n);
    } else if (precision == 64) {
        if (n == 1) {
            VectorDouble(CblasRowMajor, CblasNoTrans, m, k, 1.,
                         static_cast<const double*>(a), lda, static_cast<const double*>(b), ldb,
                         0., static_cast<double*>(out), 1);
            return AXON_OK;
        }
        Double(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.,
               static_cast<const double*>(a), lda, static_cast<const double*>(b), ldb,
               0., static_cast<double*>(out), n);
    } else {
        return AXON_BAD_LAYOUT;
    }
    return AXON_OK;
}

// RTLD_LOCAL alone does not prevent interposition by earlier global symbols.
template<class... Functions>
const char* same_library(auto first, Functions... rest) noexcept {
    Dl_info owner{}, other{};
    if (!dladdr(reinterpret_cast<const void*>(first), &owner)) return nullptr;
    if (!((dladdr(reinterpret_cast<const void*>(rest), &other) &&
          other.dli_fbase == owner.dli_fbase) && ...)) return nullptr;
    return owner.dli_fname;
}
} // namespace axon::detail
