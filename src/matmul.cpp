#include "c_alias.hpp"
#include "numeric_kernel.hpp"
#include "numeric_validation.hpp"
#include <axon/math/kernel.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define AXON_MM_AVX2
#include <immintrin.h>
#elif defined(__linux__) && (defined(__arm__) || defined(__aarch64__))
#if defined(__ARM_NEON) || (defined(__arm__) && defined(__ARM_PCS_VFP) && \
    __ARM_ARCH >= 7 && defined(__GNUC__) && !defined(__clang__))
#define AXON_MM_NEON
#include <arm_neon.h>
#endif
#endif

namespace {
using axon::math::Kernel;
using axon::detail::NumericKernel;
using std::size_t;
using std::uint32_t;
using std::uint64_t;

// Sizes can be narrowed to size_t after validating the accessible spans.
template<class T>
struct Product {
    size_t m, n, k, as, bs;
    const T *a, *b;
    T* c;
};

template<class T>
[[gnu::always_inline]] inline void baseline(const Product<T>& x) noexcept {
    // Walk B and the result by contiguous columns. The output cannot alias
    // either input, but A and B may be two views of the same allocation.
    T* __restrict__ out = x.c;
    for (size_t i = 0; i < x.m; ++i) {
        const T* left = x.a + i * x.as;
        T* row = out + i * x.n;
        if (x.n == 1) {
            T dot{};
            for (size_t p = 0; p < x.k; ++p) dot += left[p] * x.b[p * x.bs];
            row[0] = dot;
            continue;
        }
        std::fill_n(row, x.n, T{});
        for (size_t p = 0; p < x.k; ++p) {
            const T* right = x.b + p * x.bs;
            for (size_t j = 0; j < x.n; ++j) row[j] += left[p] * right[j];
        }
    }
}

#ifdef AXON_MM_AVX2
constexpr size_t packet_bytes = 32;
namespace avx2 {
constexpr bool fused = false;
#define AXON_MM_TARGET [[gnu::target("avx2")]]
#include "matmul_simd.inc"
#undef AXON_MM_TARGET
}
namespace avx2_fma {
constexpr bool fused = true;
#define AXON_MM_TARGET [[gnu::target("avx2,fma")]]
#include "matmul_simd.inc"
#undef AXON_MM_TARGET
}
#elif defined(AXON_MM_NEON)
constexpr size_t packet_bytes = 16;
#if defined(__arm__) && !defined(__ARM_NEON) && defined(__GNUC__) && !defined(__clang__)
#define AXON_MM_TARGET [[gnu::target("fpu=neon")]]
#else
#define AXON_MM_TARGET
#endif
namespace neon {
#include "matmul_simd.inc"
}
#undef AXON_MM_TARGET
#endif

template<class T, void (*multiply)(const Product<T>&) noexcept>
void multiply_unchecked(const axon_numeric_options& o, const void*, const void* a,
                        const void* b, void* out) noexcept {
    multiply({size_t(o.m), size_t(o.n), size_t(o.k), size_t(o.lda), size_t(o.ldb),
              static_cast<const T*>(a), static_cast<const T*>(b), static_cast<T*>(out)});
}

template<class T>
NumericKernel select(uint64_t m, uint64_t n, uint64_t k, uint64_t bs, uint32_t kernel) noexcept {
    const NumericKernel base{"baseline", "none", false, multiply_unchecked<T, baseline<T>>};
    if (kernel == AXON_MATH_KERNEL_BASELINE) return base;
#ifdef AXON_MM_AVX2
    if ((kernel == AXON_MATH_KERNEL_AUTO || kernel == AXON_MATH_KERNEL_AVX2) &&
        axon::math::supported(Kernel::avx2)) {
        const bool gemv = n == 1 && bs == 1 && k >= 2 * packet_bytes / sizeof(T);
        if (!gemv && (m < 4 || n < packet_bytes / sizeof(T))) return base;
        if (__builtin_cpu_supports("fma"))
            return {gemv ? "gemv_avx2_fma" : "avx2_fma", "none", true, gemv ?
                multiply_unchecked<T, avx2_fma::gemv<T>> : multiply_unchecked<T, avx2_fma::blocked<T>>};
        return {gemv ? "gemv_avx2" : "avx2", "none", false, gemv ?
            multiply_unchecked<T, avx2::gemv<T>> : multiply_unchecked<T, avx2::blocked<T>>};
    }
#elif defined(AXON_MM_NEON)
    (void)m;
#if defined(__arm__)
    constexpr bool fused = false;
    if constexpr (std::is_same_v<T, float>)
#else
    constexpr bool fused = true;
#endif
    {
        if ((kernel == AXON_MATH_KERNEL_AUTO || kernel == AXON_MATH_KERNEL_NEON) &&
            axon::math::supported(Kernel::neon)) {
            if (n == 1 && bs == 1 && k >= 2 * packet_bytes / sizeof(T))
                return {"gemv_neon", "none", fused, multiply_unchecked<T, neon::gemv<T>>};
            if (n < packet_bytes / sizeof(T)) return base;
            return {"neon", "none", fused, multiply_unchecked<T, neon::blocked<T>>};
        }
    }
#else
    (void)m; (void)n; (void)k; (void)bs;
#endif
    return kernel == AXON_MATH_KERNEL_AUTO ? base : NumericKernel{};
}

template<class T>
NumericKernel bind(const axon_numeric_options& o) noexcept {
    if (axon::detail::validation::product_shape<T>(o.m, o.n, o.k, o.lda, o.ldb)) return {};
    return select<T>(o.m, o.n, o.k, o.ldb, o.kernel);
}

template<class T>
const char* path(uint64_t m, uint64_t n, uint64_t k, uint64_t as, uint64_t bs, uint32_t kernel) noexcept {
    if (axon::detail::validation::product_shape<T>(m, n, k, as, bs)) return "invalid";
    return select<T>(m, n, k, bs, kernel).name;
}

template<class T>
int run(uint64_t m, uint64_t n, uint64_t k, const T* a, uint64_t ac, uint64_t as,
        const T* b, uint64_t bc, uint64_t bs, T* out, uint64_t oc, uint32_t kernel) noexcept {
    if (const int status = axon::detail::validation::product(m, n, k, a, ac, as, b, bc, bs, out, oc))
        return status;
    const auto impl = select<T>(m, n, k, bs, kernel);
    if (!impl.run) return AXON_INTERNAL;
    axon_numeric_options o{};
    o.m = m; o.n = n; o.k = k; o.lda = as; o.ldb = bs;
    impl.run(o, nullptr, a, b, out);
    return AXON_OK;
}
}  // namespace

extern "C" bool axon::detail::axon_bind_matmul_kernel_v1(
    const axon_numeric_options& o, NumericKernel& result, size_t size) noexcept {
    if (size != sizeof(result) || o.struct_size != sizeof(o) || o.abi_version != 1 ||
        o.op != AXON_NUMERIC_MATMUL || (o.precision != 32 && o.precision != 64)) return false;
    result = o.precision == 32 ? bind<float>(o) : bind<double>(o);
    return result.run != nullptr;
}

extern "C" const char* axon_math_matmul_path_f32(
    uint64_t m, uint64_t n, uint64_t k, uint64_t as, uint64_t bs, uint32_t kernel) noexcept {
    return path<float>(m, n, k, as, bs, kernel);
}
extern "C" const char* axon_math_matmul_path_f64(
    uint64_t m, uint64_t n, uint64_t k, uint64_t as, uint64_t bs, uint32_t kernel) noexcept {
    return path<double>(m, n, k, as, bs, kernel);
}
extern "C" const char* axon_math_matmul_packed_path_f32(
    uint64_t m, uint64_t n, uint64_t k, uint32_t kernel) noexcept {
    return path<float>(m, n, k, k, n, kernel);
}
extern "C" const char* axon_math_matmul_packed_path_f64(
    uint64_t m, uint64_t n, uint64_t k, uint32_t kernel) noexcept {
    return path<double>(m, n, k, k, n, kernel);
}

extern "C" std::int32_t axon_math_matmul_f32(
    uint64_t m, uint64_t n, uint64_t k, const float* a, uint64_t ac, uint64_t as,
    const float* b, uint64_t bc, uint64_t bs, float* out, uint64_t oc, uint32_t kernel) noexcept {
    return run(m, n, k, a, ac, as, b, bc, bs, out, oc, kernel);
}
extern "C" std::int32_t axon_math_matmul_f64(
    uint64_t m, uint64_t n, uint64_t k, const double* a, uint64_t ac, uint64_t as,
    const double* b, uint64_t bc, uint64_t bs, double* out, uint64_t oc, uint32_t kernel) noexcept {
    return run(m, n, k, a, ac, as, b, bc, bs, out, oc, kernel);
}

AXON_C_ALIAS(axon_math_matmul_f32_v1, axon_math_matmul_f32);
AXON_C_ALIAS(axon_math_matmul_f64_v1, axon_math_matmul_f64);
AXON_C_ALIAS(axon_math_matmul_path_f32_v2, axon_math_matmul_path_f32);
AXON_C_ALIAS(axon_math_matmul_path_f64_v2, axon_math_matmul_path_f64);
AXON_C_ALIAS(axon_math_matmul_path_f32_v1, axon_math_matmul_packed_path_f32);
AXON_C_ALIAS(axon_math_matmul_path_f64_v1, axon_math_matmul_packed_path_f64);
