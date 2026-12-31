#include "c_alias.hpp"
#include "numeric_panels.hpp"
#include "numeric_validation.hpp"
#include <axon/math/kernel.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(AXON_ARMV6_TILES) && (!defined(__arm__) || __ARM_ARCH != 6)
#error "AXON_WITH_ARMV6_TILES is specific to ARMv6"
#endif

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

// A skinny B row cannot supply a complete packet. Assemble its low and
// high halves from the first and last half-packets *inside* the row.
// Overlapping lanes compute the same columns in the same K order, so
// duplicate stores are identical and there are no inactive 0 * inf lanes.
template<size_t rows, bool small>
AXON_MM_TARGET [[gnu::always_inline]] inline void narrow_rows(
    const Product<float>& x, size_t i) noexcept {
    using Packet [[gnu::vector_size(small ? 16 : 32)]] = float;
    constexpr size_t half = small ? 2 : 4;
    const size_t offset = x.n - half;
    const auto* left = x.a + i * x.as;
    Packet sums[rows]{};
    for (size_t p = 0; p < x.k; ++p) {
        const auto* b = x.b + p * x.bs;
        Packet right;
        if constexpr (small) {
            const auto lo = _mm_castsi128_ps(_mm_loadu_si64(b));
            const auto hi = _mm_castsi128_ps(_mm_loadu_si64(b + offset));
            right = _mm_movelh_ps(lo, hi);
        } else {
            const auto lo = _mm_loadu_ps(b);
            auto hi = _mm_loadu_ps(b + offset);
            // QEMU 8.2 reads past the last column on a memory VINSERTF128.
            // Keep the 16-byte load separate, including at a page boundary.
            asm("" : "+x"(hi));
            right = _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
        }
        // Match the original scalar path's separate multiply and add.
        #pragma GCC unroll 6
        for (size_t r = 0; r < rows; ++r)
            sums[r] += left[r * x.as + p] * right;
    }
    for (size_t r = 0; r < rows; ++r) {
        auto* c = x.c + (i + r) * x.n;
        if constexpr (small) {
            _mm_storeu_si64(c, _mm_castps_si128(sums[r]));
            _mm_storeu_si64(c + offset, _mm_castps_si128(_mm_movehl_ps(sums[r], sums[r])));
        } else {
            _mm_storeu_ps(c, _mm256_castps256_ps128(sums[r]));
            _mm_storeu_ps(c + offset, _mm256_extractf128_ps(sums[r], 1));
        }
    }
}

template<bool small>
AXON_MM_TARGET void narrow(const Product<float>& x) noexcept {
    size_t i = 0;
    for (; x.m - i >= 6; i += 6) narrow_rows<6, small>(x, i);
    for (; i < x.m; ++i) narrow_rows<1, small>(x, i);
}
#undef AXON_MM_TARGET
}
namespace avx2_fma {
constexpr bool fused = true;
#define AXON_MM_TARGET [[gnu::target("avx2,fma")]]
#include "matmul_simd.inc"

// Measured alternative to dot<2, 4>. Sharing B across both rows leaves
// eight independent accumulators. Keep the same four-chain FP32 tree and
// scalar tail as the unaligned baseline. The binder excludes peeled heads.
AXON_MM_TARGET inline float sum4(__m256 a, __m256 b, __m256 c, __m256 d) noexcept {
    const auto v = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
    auto h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
}

AXON_MM_TARGET void gemv_pairs(const Product<float>& x) noexcept {
    const auto end = x.k - x.k % 32;
    size_t i = 0;
    for (; i + 2 <= x.m; i += 2) {
        const auto* first = x.a + i * x.as;
        const auto* second = first + x.as;
        __m256 lo[4]{}, hi[4]{};
        for (size_t p = 0; p < end; p += 32) {
            #pragma GCC unroll 4
            for (size_t q = 0; q < 4; ++q) {
                const size_t j = p + 8 * q;
                const auto weights = _mm256_loadu_ps(x.b + j);
                lo[q] = _mm256_fmadd_ps(weights, _mm256_loadu_ps(first + j), lo[q]);
                hi[q] = _mm256_fmadd_ps(weights, _mm256_loadu_ps(second + j), hi[q]);
            }
        }
        float a = sum4(lo[0], lo[1], lo[2], lo[3]);
        float b = sum4(hi[0], hi[1], hi[2], hi[3]);
        if (end < x.k) {
            a += first[end] * x.b[end];
            b += second[end] * x.b[end];
        }
        x.c[i] = a;
        x.c[i + 1] = b;
    }
    if (i < x.m) dot<1, 4>(x, i);
}

// A 128x16 stripe fits the same 16 KiB as a 64x32 slice. Complete each
// dot product before storing C, with twelve independent vector accumulators
// for three rows and eight for the two-row tail.
template<unsigned rows>
AXON_MM_TARGET [[gnu::always_inline]] inline void stripe_16(
    const double* a, const double* b, double* c) noexcept {
    __m256d sums[rows][4]{};
    for (unsigned p = 0; p < 128; ++p) {
        __m256d right[4];
        #pragma GCC unroll 4
        for (unsigned j = 0; j < 4; ++j)
            right[j] = _mm256_loadu_pd(b + 16 * p + 4 * j);
        #pragma GCC unroll 3
        for (unsigned i = 0; i < rows; ++i) {
            const auto left = _mm256_broadcast_sd(a + 128 * i + p);
            #pragma GCC unroll 4
            for (unsigned j = 0; j < 4; ++j)
                sums[i][j] = _mm256_fmadd_pd(left, right[j], sums[i][j]);
        }
    }
    for (unsigned i = 0; i < rows; ++i)
        for (unsigned j = 0; j < 4; ++j)
            _mm256_storeu_pd(c + 128 * i + 4 * j, sums[i][j]);
}

AXON_MM_TARGET void snapshot_3x16(const axon_numeric_options&, const void* table,
                                 const void* a, const void*, void* out) noexcept {
    const auto& layout = *static_cast<const axon::detail::PanelLayout*>(table);
    const auto* left = static_cast<const double*>(a);
    auto* dest = static_cast<double*>(out);
    for (unsigned j = 0; j < 128; j += 16) {
        const auto* right = static_cast<const double*>(layout.buffer) + j * 128;
        for (unsigned i = 0; i < 126; i += 3)
            stripe_16<3>(left + i * 128, right, dest + i * 128 + j);
        stripe_16<2>(left + 126 * 128, right, dest + 126 * 128 + j);
    }
}
#undef AXON_MM_TARGET
}
#ifdef AXON_WITH_AVX512
namespace avx512 {
constexpr size_t packet_bytes = 64;
#define AXON_MM_ZMM
#define AXON_MM_TARGET [[gnu::target("avx512f,fma")]]
#include "matmul_simd.inc"
#undef AXON_MM_TARGET
#undef AXON_MM_ZMM
}
#endif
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
template<class T, size_t width>
NumericKernel short_kernel() noexcept {
#ifdef AXON_MM_AVX2
    if (__builtin_cpu_supports("fma"))
        return {"gemv_short_avx2_fma", "none", true,
                multiply_unchecked<T, avx2_fma::short_gemv<width>>};
    return {"gemv_short_avx2", "none", false,
            multiply_unchecked<T, avx2::short_gemv<width>>};
#else
    return {"gemv_short_neon", "none", neon::fused,
            multiply_unchecked<T, neon::short_gemv<width>>};
#endif
}

template<class T>
NumericKernel short_product(uint64_t m, uint64_t k, uint64_t as) noexcept {
    if (m < 8 || as != k) return {};
    switch (k) {
    case 2: return short_kernel<T, 2>();
    case 3: return short_kernel<T, 3>();
    case 4: return short_kernel<T, 4>();
#ifdef AXON_MM_AVX2
    case 8:
        if constexpr (std::is_same_v<T, float>) return short_kernel<T, 8>();
        return {};
#endif
    default: return {};
    }
}
#endif

// A fixed trip count exposes independent packed rows on scalar targets.
// The explicit baseline stays available for calibration and diagnostics.
template<class T, size_t width>
void short_scalar(const Product<T>& x) noexcept {
    T* __restrict__ result = x.c;
    for (size_t i = 0; i < x.m; ++i) {
        T sum{};
        for (size_t j = 0; j < width; ++j) sum += x.a[i * width + j] * x.b[j];
        result[i] = sum;
    }
}

template<class T>
NumericKernel select(uint64_t m, uint64_t n, uint64_t k, uint64_t as, uint64_t bs, uint32_t kernel) noexcept {
    const NumericKernel base{"baseline", "none", false, multiply_unchecked<T, baseline<T>>};
    if (kernel == AXON_MATH_KERNEL_BASELINE) return base;
#ifdef AXON_MM_AVX2
    if ((kernel == AXON_MATH_KERNEL_AUTO || kernel == AXON_MATH_KERNEL_AVX2) &&
        axon::math::supported(Kernel::avx2)) {
        if (n == 1 && bs == 1 && k <= 8) {
            if (const auto fixed = short_product<T>(m, k, as); fixed.run) return fixed;
        }
        if constexpr (std::is_same_v<T, float>) {
            if (m >= 6 && n >= 2 && n < 8 && k >= 7 && k <= 64)
                return {"narrow_avx2", "none", false, n <= 4 ?
                    multiply_unchecked<T, avx2::narrow<true>> : multiply_unchecked<T, avx2::narrow<false>>};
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
            if (n == 1 && bs == 1 && k <= 4) {
                if (const auto fixed = short_product<T>(m, k, as); fixed.run) return fixed;
            }
            if (n == 1 && bs == 1 && k >= 2 * packet_bytes / sizeof(T))
                return {"gemv_neon", "none", neon::fused, multiply_unchecked<T, neon::gemv<T>>};
            if (n < packet_bytes / sizeof(T)) return base;
            return {"neon", "none", neon::fused, multiply_unchecked<T, neon::blocked<T>>};
        }
    }
#endif
    if (kernel != AXON_MATH_KERNEL_AUTO) return {};
#ifdef AXON_ARMV6_TILES
    // Preserve the explicit reference and strided paths. No packing,
    // workspace or floating-point reassociation on these ARM1176 shapes.
    if (m == n && k == n && as == n && bs == n) {
        if (n == 16 || n == 32)
            return {"scalar_2x4", "none", false, multiply_unchecked<T, scalar_tiles<T, 4>>};
        if (n == 64)
            return {"scalar_2x4_kn32", "none", false, multiply_unchecked<T, scalar_tiles<T, 4, 32>>};
    }
#endif
    // ARMv6 has no NEON, ARMv7 NEON has no double-precision lanes.
    if (m >= 8 && n == 1 && as == k && bs == 1) {
        switch (k) {
        case 2: return {"gemv_short_scalar", "none", false, multiply_unchecked<T, short_scalar<T, 2>>};
        case 3: return {"gemv_short_scalar", "none", false, multiply_unchecked<T, short_scalar<T, 3>>};
        case 4: return {"gemv_short_scalar", "none", false, multiply_unchecked<T, short_scalar<T, 4>>};
        }
    }
    return base;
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

extern "C" bool axon::detail::axon_bind_gemv_pairs_kernel(
    const axon_numeric_options& o, NumericKernel& result, size_t size) noexcept {
    if (size != sizeof(result)) return false;
    result = {};
#ifdef AXON_MM_AVX2
    // Preserve the existing fixed widths. For K >= 512 and an eight-float
    // stride the reference may peel a pointer-dependent head at execution.
    if (o.kernel || o.precision != 32 || o.m < 2 || o.n != 1 || o.ldb != 1 ||
        o.k < 33 || o.k % 32 > 1 || o.k == 64 || o.k == 256 ||
        (o.k >= 512 && o.lda % 8 == 0)) return false;
    NumericKernel reference;
    if (!axon_bind_matmul_kernel_v1(o, reference, sizeof(reference)) ||
        reference.run != multiply_unchecked<float, avx2_fma::gemv<float>>) return false;
    result = {"gemv_pairs_avx2_fma", "none", true, multiply_unchecked<float, avx2_fma::gemv_pairs>};
    return true;
#else
    (void)o;
    return false;
#endif
}

extern "C" const char* axon::detail::axon_bind_avx512_kernel(
    const axon_numeric_options& o, unsigned rows, NumericKernel& result, size_t size) noexcept {
    if (size != sizeof(result)) return "abi_mismatch";
    result = {};
    if ((rows != 4 && rows != 6 && rows != 8) || o.kernel || o.op != AXON_NUMERIC_MATMUL ||
        o.m < rows || o.k < 16 || o.n < 16) return "ineligible";
#if defined(AXON_MM_AVX2) && defined(AXON_WITH_AVX512)
    // The compiler's runtime feature checks also require the operating
    // system to preserve the corresponding register state.
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("avx2")) return "unsupported";
    NumericKernel reference;
    if (!axon_bind_matmul_kernel_v1(o, reference, sizeof(reference))) return "invalid_shape";
    auto setup = [&]<class T>() {
        if (rows == 8)
            result = {"avx512_8_fma", "none", true, multiply_unchecked<T, avx512::blocked<T, 8>>};
        else if (rows == 6)
            result = {"avx512_6_fma", "none", true, multiply_unchecked<T, avx512::blocked<T, 6>>};
        else
            result = {"avx512_4_fma", "none", true, multiply_unchecked<T, avx512::blocked<T, 4>>};
    };
    if (o.precision == 32) setup.operator()<float>();
    else setup.operator()<double>();
    return "available";
#else
    return "not_built";
#endif
}

extern "C" bool axon::detail::axon_bind_panel_kernel(
    const axon_numeric_options& o, unsigned rows, PanelMode mode, NumericKernel& result,
    size_t size, size_t layout_size) noexcept {
    NumericKernel reference;
    if (size != sizeof(result) || layout_size != sizeof(PanelLayout) ||
        (rows != 3 && rows != 4 && rows != 6) || o.kernel || o.n <= 1 ||
        !axon_bind_matmul_kernel_v1(o, reference, sizeof(reference))) return false;
    if (rows == 3) {
#ifdef AXON_MM_AVX2
        if (mode == PanelMode::snapshot && o.precision == 64 &&
            o.m == 128 && o.n == 128 && o.k == 128 && o.lda == 128 && o.ldb == 128 &&
            reference.run == multiply_unchecked<double, avx2_fma::blocked<double>>) {
            result = {"packed_b_snapshot_3x16", "none", true, avx2_fma::snapshot_3x16};
            return true;
        }
#endif
        return false;
    }
    auto setup = [&]<class T>() {
        const auto name = mode == PanelMode::live ? "packed_b" :
                          mode == PanelMode::snapshot ? "packed_b_snapshot" :
                          rows == 6 ? "panel_6" : "panel_4";
        (void)name;
#ifdef AXON_MM_AVX2
        if (reference.run == multiply_unchecked<T, avx2_fma::blocked<T>>) {
            result = {name, "none", true, rows == 6 ? avx2_fma::panels<T,6> : avx2_fma::panels<T,4>};
            return true;
        }
        if (reference.run == multiply_unchecked<T, avx2::blocked<T>>) {
            result = {name, "none", false, rows == 6 ? avx2::panels<T,6> : avx2::panels<T,4>};
            return true;
        }
#elif defined(AXON_MM_NEON)
#if defined(__arm__)
        if constexpr (std::is_same_v<T, float>)
#endif
        if (reference.run == multiply_unchecked<T, neon::blocked<T>>) {
            result = {name, "none", neon::fused, rows == 6 ? neon::panels<T,6> : neon::panels<T,4>};
            return true;
        }
#endif
        return false;
    };
    return o.precision == 32 ? setup.operator()<float>() : setup.operator()<double>();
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
