#pragma once
#include <cstddef>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
namespace axon::inference::detail {

// Only complete 4x16 tiles. The prepared RHS is [K,N]. Match the native
// AVX2/FMA K order, add bias after the dot, then optionally apply ReLU.
// Neither the dot nor the biased value needs a separate arena slot.
[[gnu::target("avx2,fma")]]
inline void linear_tiles(const float* a, const float* b, const float* bias, float* out,
                         std::size_t m, std::size_t k, std::size_t n, bool relu) {
    for (std::size_t i=0; i<m; i+=4) {
        for (std::size_t j=0; j<n; j+=16) {
            __m256 lo[4]{}, hi[4]{};
            for (std::size_t p=0; p<k; ++p) {
                const auto u=_mm256_loadu_ps(b+p*n+j), v=_mm256_loadu_ps(b+p*n+j+8);
                for (unsigned r=0; r<4; ++r) {
                    const auto x=_mm256_broadcast_ss(a+(i+r)*k+p);
                    lo[r]=_mm256_fmadd_ps(x,u,lo[r]);
                    hi[r]=_mm256_fmadd_ps(x,v,hi[r]);
                }
            }
            const auto u=_mm256_loadu_ps(bias+j), v=_mm256_loadu_ps(bias+j+8);
            for (unsigned r=0; r<4; ++r) {
                auto l=_mm256_add_ps(lo[r],u), h=_mm256_add_ps(hi[r],v);
                if (relu) {
                    // Preserve NaNs and signed zero in the second operand.
                    l=_mm256_max_ps(_mm256_setzero_ps(),l);
                    h=_mm256_max_ps(_mm256_setzero_ps(),h);
                }
                _mm256_storeu_ps(out+(i+r)*n+j,l);
                _mm256_storeu_ps(out+(i+r)*n+j+8,h);
            }
        }
    }
}
} // namespace axon::inference::detail
#endif
