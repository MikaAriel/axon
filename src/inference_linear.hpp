#pragma once
#include <cstddef>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <stdexcept>
namespace axon::inference::detail {

// A tile has 1..4 rows and one or two complete AVX vectors. Specialize
// both dimensions so a short panel never touches a nonexistent row or
// reads a second vector beyond the last eight columns of the packed RHS.
template<unsigned Rows, unsigned Vectors>
[[gnu::target("avx2,fma"), gnu::always_inline]]
inline void linear_tile(const float* a, const float* b, const float* bias, float* out,
                        std::size_t k, std::size_t n, bool relu) {
    static_assert(Rows>=1 && Rows<=4 && Vectors>=1 && Vectors<=2);
    __m256 dot[Rows][Vectors]{};
    for (std::size_t p=0; p<k; ++p) {
        __m256 weights[Vectors];
        for (unsigned v=0; v<Vectors; ++v)
            weights[v]=_mm256_loadu_ps(b+p*n+8*v);
        for (unsigned r=0; r<Rows; ++r) {
            const auto x=_mm256_broadcast_ss(a+r*k+p);
            for (unsigned v=0; v<Vectors; ++v)
                dot[r][v]=_mm256_fmadd_ps(x,weights[v],dot[r][v]);
        }
    }
    for (unsigned v=0; v<Vectors; ++v) {
        const auto offset=_mm256_loadu_ps(bias+8*v);
        for (unsigned r=0; r<Rows; ++r) {
            auto value=_mm256_add_ps(dot[r][v],offset);
            // The second operand preserves NaNs and signed zero.
            if (relu) value=_mm256_max_ps(_mm256_setzero_ps(),value);
            _mm256_storeu_ps(out+r*n+8*v,value);
        }
    }
}

template<unsigned Rows>
[[gnu::target("avx2,fma"), gnu::always_inline]]
inline void linear_rows(const float* a, const float* b, const float* bias, float* out,
                        std::size_t k, std::size_t n, bool relu) {
    std::size_t j=0;
    for (; n-j>=16; j+=16)
        linear_tile<Rows,2>(a,b+j,bias+j,out+j,k,n,relu);
    if (n-j==8)
        linear_tile<Rows,1>(a,b+j,bias+j,out+j,k,n,relu);
}

// The prepared RHS is [K,N]. Keep the native FMA order along K and add
// bias after the dot, without materializing either intermediate matrix.
[[gnu::target("avx2,fma")]]
inline void linear_tiles(const float* a, const float* b, const float* bias, float* out,
                         std::size_t m, std::size_t k, std::size_t n, bool relu) {
    if (n%8) throw std::invalid_argument("linear tile width must be divisible by eight");
    std::size_t i=0;
    for (; m-i>=4; i+=4)
        linear_rows<4>(a+i*k,b,bias,out+i*n,k,n,relu);
    switch (m-i) {
    case 3: linear_rows<3>(a+i*k,b,bias,out+i*n,k,n,relu); break;
    case 2: linear_rows<2>(a+i*k,b,bias,out+i*n,k,n,relu); break;
    case 1: linear_rows<1>(a+i*k,b,bias,out+i*n,k,n,relu); break;
    }
}

// GEMV reads consecutive vectors along K from the original [N,K] weight.
// Four output channels and two interleaved dot products per channel hide
// FMA latency. The final partial block never fetches absent weight rows.
template<unsigned Rows>
[[gnu::target("avx2,fma"), gnu::always_inline]]
inline void linear_vector_block(const float* x, const float* w, const float* bias,
                                float* y, std::size_t k, bool relu) {
    static_assert(Rows>=1 && Rows<=4);
    __m256 even[4]{}, odd[4]{};
    std::size_t p=0;
    for (; k-p>=16; p+=16) {
        const auto a=_mm256_loadu_ps(x+p), b=_mm256_loadu_ps(x+p+8);
        for (unsigned r=0; r<Rows; ++r) {
            even[r]=_mm256_fmadd_ps(a,_mm256_loadu_ps(w+r*k+p),even[r]);
            odd[r]=_mm256_fmadd_ps(b,_mm256_loadu_ps(w+r*k+p+8),odd[r]);
        }
    }
    if (p<k) {
        const auto a=_mm256_loadu_ps(x+p);
        for (unsigned r=0; r<Rows; ++r)
            even[r]=_mm256_fmadd_ps(a,_mm256_loadu_ps(w+r*k+p),even[r]);
    }
    for (unsigned r=0; r<Rows; ++r) even[r]=_mm256_add_ps(even[r],odd[r]);
    const auto pairs01=_mm256_hadd_ps(even[0],even[1]);
    const auto pairs23=_mm256_hadd_ps(even[2],even[3]);
    const auto halves=_mm256_hadd_ps(pairs01,pairs23);
    const auto dot=_mm_add_ps(_mm256_castps256_ps128(halves),_mm256_extractf128_ps(halves,1));
    const auto mask=_mm_setr_epi32(-1,Rows>=2 ? -1 : 0,Rows>=3 ? -1 : 0,Rows>=4 ? -1 : 0);
    const auto offset=Rows==4 ? _mm_loadu_ps(bias) : _mm_maskload_ps(bias,mask);
    auto value=_mm_add_ps(dot,offset);
    if (relu) value=_mm_max_ps(_mm_setzero_ps(),value);
    if constexpr (Rows==4) _mm_storeu_ps(y,value);
    else _mm_maskstore_ps(y,mask,value);
}

// This reduction tree can round differently from linear_tiles. The caller
// must qualify it separately on the intended model and input shape.
[[gnu::target("avx2,fma")]]
inline void linear_vector(const float* x, const float* weight_nk, const float* bias,
                          float* y, std::size_t k, std::size_t n, bool relu) {
    if (!k || k%8) throw std::invalid_argument("linear vector needs a positive inner multiple of eight");
    std::size_t j=0;
    for (; n-j>=4; j+=4)
        linear_vector_block<4>(x,weight_nk+j*k,bias+j,y+j,k,relu);
    switch (n-j) {
    case 3: linear_vector_block<3>(x,weight_nk+j*k,bias+j,y+j,k,relu); break;
    case 2: linear_vector_block<2>(x,weight_nk+j*k,bias+j,y+j,k,relu); break;
    case 1: linear_vector_block<1>(x,weight_nk+j*k,bias+j,y+j,k,relu); break;
    }
}
} // namespace axon::inference::detail
#endif
