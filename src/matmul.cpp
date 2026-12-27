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

template<class T, bool hoist = false>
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
            if constexpr (hoist) {
                const T aik = left[p];
                for (size_t j = 0; j < x.n; ++j) row[j] += aik * right[j];
            } else {
                for (size_t j = 0; j < x.n; ++j) row[j] += left[p] * right[j];
            }
        }
    }
}

// Keep each output's reduction in increasing k order. Only a K block
// boundary spills the partial sum. Neither input requires packing or
// disjoint storage and padding beyond the last element is never read.
template<class T, size_t columns, size_t block = 0>
void scalar_tiles(const Product<T>& x) noexcept {
    const size_t nc = block ? block : x.n, kc = block ? block : x.k;
    for (size_t jj = 0; jj < x.n; jj += nc) {
        const size_t end = std::min(x.n, jj + nc);
        for (size_t kk = 0; kk < x.k; kk += kc) {
            const size_t stop = std::min(x.k, kk + kc);
            for (size_t i = 0; i < x.m; i += 2) {
                const T* a = x.a + i * x.as;
                T* c = x.c + i * x.n;
                size_t j = jj;
                if (i + 1 < x.m) {
                    for (; j + columns <= end; j += columns) {
                        T first[columns]{}, second[columns]{};
                        if (kk) {
                            std::copy_n(c + j, columns, first);
                            std::copy_n(c + x.n + j, columns, second);
                        }
                        for (size_t p = kk; p < stop; ++p) {
                            const T a0 = a[p], a1 = a[x.as + p];
                            const T* b = x.b + p * x.bs + j;
                            for (size_t l = 0; l < columns; ++l) {
                                first[l] += a0 * b[l];
                                second[l] += a1 * b[l];
                            }
                        }
                        std::copy_n(first, columns, c + j);
                        std::copy_n(second, columns, c + x.n + j);
                    }
                }
                // Include the unpaired row and any remaining columns.
                for (size_t r = i; r < std::min(i + 2, x.m); ++r) {
                    for (size_t l = j; l < end; ++l) {
                        T& out = x.c[r * x.n + l];
                        T sum = kk ? out : T{};
                        for (size_t p = kk; p < stop; ++p)
                            sum += x.a[r * x.as + p] * x.b[p * x.bs + l];
                        out = sum;
                    }
                }
            }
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
#ifdef __aarch64__
constexpr bool fused = true;
#else
constexpr bool fused = false;
#endif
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
void trials(const axon_numeric_options& o, axon::detail::KernelTrials& result) noexcept {
    auto add = [&](const char* name, auto run) {
        result.entries[result.count++] = {name, "none", false, run};
    };
    if (o.n == 1) {
        if (o.m >= 2) add("gemv_scalar_2x1", multiply_unchecked<T, scalar_tiles<T, 1>>);
        return;
    }
    add("scalar_hoist", multiply_unchecked<T, baseline<T, true>>);
    if (o.m < 2) return;
    add("scalar_2x2", multiply_unchecked<T, scalar_tiles<T, 2>>);
    if (o.n < 4) return;
    add("scalar_2x4", multiply_unchecked<T, scalar_tiles<T, 4>>);
    if (o.n > 32 || o.k > 32)
        add("scalar_2x4_kn32", multiply_unchecked<T, scalar_tiles<T, 4, 32>>);
    if (o.n > 64 || o.k > 64)
        add("scalar_2x4_kn64", multiply_unchecked<T, scalar_tiles<T, 4, 64>>);
}

#if defined(AXON_MM_AVX2) || defined(AXON_MM_NEON)
// Call only after the requested ISA and CPU capabilities have been checked.
template<size_t width>
NumericKernel short_kernel() noexcept {
#ifdef AXON_MM_AVX2
    if (__builtin_cpu_supports("fma"))
        return {"gemv_short_avx2_fma", "none", true,
                multiply_unchecked<float, avx2_fma::short_gemv<width>>};
    return {"gemv_short_avx2", "none", false,
            multiply_unchecked<float, avx2::short_gemv<width>>};
#else
    return {"gemv_short_neon", "none", neon::fused,
            multiply_unchecked<float, neon::short_gemv<width>>};
#endif
}

NumericKernel short_product(uint64_t m, uint64_t k, uint64_t as) noexcept {
    if (m < 8 || as != k) return {};
    switch (k) {
    case 2: return short_kernel<2>();
    case 3: return short_kernel<3>();
    case 4: return short_kernel<4>();
#ifdef AXON_MM_AVX2
    case 8: return short_kernel<8>();
#endif
    default: return {};
    }
}
#endif

template<class T>
NumericKernel select(uint64_t m, uint64_t n, uint64_t k, uint64_t as, uint64_t bs, uint32_t kernel) noexcept {
    const NumericKernel base{"baseline", "none", false, multiply_unchecked<T, baseline<T>>};
    if (kernel == AXON_MATH_KERNEL_BASELINE) return base;
#ifdef AXON_MM_AVX2
    if ((kernel == AXON_MATH_KERNEL_AUTO || kernel == AXON_MATH_KERNEL_AVX2) &&
        axon::math::supported(Kernel::avx2)) {
        if constexpr (std::is_same_v<T, float>) {
            if (n == 1 && bs == 1 && k <= 8) {
                if (const auto fixed = short_product(m, k, as); fixed.run) return fixed;
            }
        }
        const bool gemv = n == 1 && bs == 1 && k >= 2 * packet_bytes / sizeof(T);
        if (!gemv && (m < 4 || n < packet_bytes / sizeof(T))) return base;
        if (__builtin_cpu_supports("fma"))
            return {gemv ? "gemv_avx2_fma" : "avx2_fma", "none", true, gemv ?
                multiply_unchecked<T, avx2_fma::gemv<T>> : multiply_unchecked<T, avx2_fma::blocked<T>>};
        return {gemv ? "gemv_avx2" : "avx2", "none", false, gemv ?
            multiply_unchecked<T, avx2::gemv<T>> : multiply_unchecked<T, avx2::blocked<T>>};
    }
#elif defined(AXON_MM_NEON)
#if defined(__arm__)
    if constexpr (std::is_same_v<T, float>)
#endif
    {
        if ((kernel == AXON_MATH_KERNEL_AUTO || kernel == AXON_MATH_KERNEL_NEON) &&
            axon::math::supported(Kernel::neon)) {
            if constexpr (std::is_same_v<T, float>) {
                if (n == 1 && bs == 1 && k <= 4) {
                    if (const auto fixed = short_product(m, k, as); fixed.run) return fixed;
                }
            }
            if (n == 1 && bs == 1 && k >= 2 * packet_bytes / sizeof(T))
                return {"gemv_neon", "none", neon::fused, multiply_unchecked<T, neon::gemv<T>>};
            if (n < packet_bytes / sizeof(T)) return base;
            return {"neon", "none", neon::fused, multiply_unchecked<T, neon::blocked<T>>};
        }
    }
#else
    (void)m; (void)n; (void)k; (void)as; (void)bs;
#endif
    return kernel == AXON_MATH_KERNEL_AUTO ? base : NumericKernel{};
}

template<class T>
NumericKernel bind(const axon_numeric_options& o) noexcept {
    if (axon::detail::validation::product_shape<T>(o.m, o.n, o.k, o.lda, o.ldb)) return {};
    return select<T>(o.m, o.n, o.k, o.lda, o.ldb, o.kernel);
}

template<class T>
const char* path(uint64_t m, uint64_t n, uint64_t k, uint64_t as, uint64_t bs, uint32_t kernel) noexcept {
    if (axon::detail::validation::product_shape<T>(m, n, k, as, bs)) return "invalid";
    return select<T>(m, n, k, as, bs, kernel).name;
}

template<class T>
int run(uint64_t m, uint64_t n, uint64_t k, const T* a, uint64_t ac, uint64_t as,
        const T* b, uint64_t bc, uint64_t bs, T* out, uint64_t oc, uint32_t kernel) noexcept {
    if (const int status = axon::detail::validation::product(m, n, k, a, ac, as, b, bc, bs, out, oc))
        return status;
    const auto impl = select<T>(m, n, k, as, bs, kernel);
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

extern "C" bool axon::detail::axon_matmul_trials_v1(
    const axon_numeric_options& o, KernelTrials& result, size_t size) noexcept {
    NumericKernel reference;
    if (size != sizeof(result) || o.kernel || !axon_bind_matmul_kernel_v1(o, reference, sizeof(reference)))
        return false;
    result = {};
    if (o.precision == 32) trials<float>(o, result);
    else trials<double>(o, result);
    return true;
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
