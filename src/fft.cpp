#include "c_alias.hpp"
#include "numeric_validation.hpp"
#include "numeric_kernel.hpp"
#include <cstring>
#include <axon/math/kernel.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <type_traits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define AXON_FFT_AVX2
#include <immintrin.h>
#elif defined(__linux__) && (defined(__arm__) || defined(__aarch64__)) && \
    (defined(__ARM_NEON) || (defined(__arm__) && defined(__ARM_PCS_VFP) && \
     __ARM_ARCH >= 7 && defined(__GNUC__) && !defined(__clang__)))
#define AXON_FFT_NEON
#include <arm_neon.h>
#endif

#if defined(__aarch64__) || (defined(__arm__) && __ARM_ARCH >= 7 && \
                              (defined(__GNUC__) || defined(__clang__)))
#define AXON_FFT_RBIT
#if defined(__aarch64__)
#include <arm_acle.h>
#endif
#endif

namespace {
using axon::detail::NumericKernel;
using axon::math::Kernel;
using axon::math::supported;
using std::size_t;
using u64 = std::uint64_t;
using u32 = std::uint32_t;

using axon::detail::validation::length_status;
using axon::detail::validation::buffer_status;
using axon::detail::validation::overlaps;

enum class Path { baseline, avx2, avx2_fma, neon, invalid };

template<class T>
Path select(u64 n, u32 kernel) noexcept {
    if (kernel == AXON_MATH_KERNEL_BASELINE || (kernel == AXON_MATH_KERNEL_AUTO && n < 16))
        return Path::baseline;
#ifdef AXON_FFT_AVX2
    // For 16 FP32 points the sole vector stage barely repaid dispatch on
    // the measured x86 host. Keep it available for explicit comparisons.
    if (kernel == AXON_MATH_KERNEL_AUTO && std::is_same_v<T, float> && n == 16)
        return Path::baseline;
    if ((kernel == AXON_MATH_KERNEL_AUTO || kernel == AXON_MATH_KERNEL_AVX2) &&
        supported(Kernel::avx2)) {
        if (n < 16) return Path::baseline;
        return __builtin_cpu_supports("fma") ? Path::avx2_fma : Path::avx2;
    }
#elif defined(AXON_FFT_NEON)
#if !defined(__aarch64__)
    if constexpr (std::is_same_v<T, float>)
#endif
    {
        if ((kernel == AXON_MATH_KERNEL_AUTO || kernel == AXON_MATH_KERNEL_NEON) &&
            supported(Kernel::neon)) return n >= 16 ? Path::neon : Path::baseline;
    }
#endif
    return kernel == AXON_MATH_KERNEL_AUTO ? Path::baseline : Path::invalid;
}

constexpr u64 inner_length(u64 n) noexcept { return n > 1 ? n / 2 : 1; }

template<class T>
const char* path_name(u64 n, u32 kernel, bool real = false) noexcept {
    if (length_status<T>(n)) return "invalid";
    switch (select<T>(real ? inner_length(n) : n, kernel)) {
        case Path::baseline: return "baseline";
        case Path::avx2_fma:
        case Path::avx2: return "avx2";
        case Path::neon: return "neon";
        default: return "invalid";
    }
}

// A stage of m points uses table[m/2:m] for the first m/4 complex roots.
// The second quarter is the first rotated by -i (forward) or +i (inverse).
// Thus every stage reads contiguous roots and one table occupies n scalars.
template<class T>
int prepare(u64 n, T* table, u64 count) noexcept {
    if (int status = length_status<T>(n)) return status;
    if (int status = buffer_status(table, count, n)) return status;
    std::fill_n(table, std::min<u64>(4, n), T{});
    table[0] = 1;
    if (n < 8) return AXON_OK;
    const auto size = static_cast<size_t>(n);
    const double angle = -std::numbers::pi / static_cast<double>(size);
    for (size_t j = 0; j < size / 2; j += 2) {
        table[size / 2 + j] = static_cast<T>(std::cos(angle * j));
        table[size / 2 + j + 1] = static_cast<T>(std::sin(angle * j));
    }
    for (size_t m = size / 2; m >= 8; m /= 2) {
        for (size_t j = 0; j < m / 2; j += 2) {
            table[m / 2 + j] = table[m + 2 * j];
            table[m / 2 + j + 1] = table[m + 2 * j + 1];
        }
    }
    return AXON_OK;
}

template<class T>
inline void butterfly(T* a, T* b, T wr, T wi) noexcept {
    const T re = wr * b[0] - wi * b[1], im = wr * b[1] + wi * b[0];
    b[0] = a[0] - re;
    b[1] = a[1] - im;
    a[0] += re;
    a[1] += im;
}

template<class T>
inline void swap_pair(T* a, T* b) noexcept {
    T tmp[2];
    std::memcpy(tmp, a, sizeof(tmp));
    std::memcpy(a, b, sizeof(tmp));
    std::memcpy(b, tmp, sizeof(tmp));
}

// Only reverse even indices in the first half. For reverse(i) = j,
// reverse(i+1) = j+h and reverse(i+h) = j+1. This gives one unconditional
// swap across halves. The two within-half swaps are mirror images.
template<class T>
[[gnu::always_inline]] inline void permute(const T* in, T* out, size_t n) noexcept {
    if (n <= 2) {
        if (in != out) std::copy_n(in, 2 * n, out);
        return;
    }
    constexpr size_t pair_bytes = 2 * sizeof(T);
    const size_t h = n / 2;
    for (size_t i = 0, j = 0; i < h; i += 2) {
#ifdef AXON_FFT_RBIT
#if defined(__aarch64__)
        const size_t r = __rbitl(i);
#else
        size_t r;
        asm("rbit %0, %1" : "=r"(r) : "r"(i));
#endif
        j = r >> (std::countl_zero(n) + 1);
#endif
        if (in != out) {
            std::memcpy(out + 2 * i, in + 2 * j, pair_bytes);
            std::memcpy(out + 2 * (i + 1), in + 2 * (j + h), pair_bytes);
            std::memcpy(out + 2 * (i + h), in + 2 * (j + 1), pair_bytes);
            std::memcpy(out + 2 * (i + h + 1), in + 2 * (j + h + 1), pair_bytes);
        } else {
            swap_pair(out + 2 * (i + 1), out + 2 * (j + h));
            if (i < j) {
                swap_pair(out + 2 * i, out + 2 * j);
                swap_pair(out + 2 * (n - 1 - i), out + 2 * (n - 1 - j));
            }
        }
#ifndef AXON_FFT_RBIT
        // Increment the reversed counter by flipping its leading bits.
        j ^= h - (h >> std::countr_zero(i + 2));
#endif
    }
}

#ifdef AXON_FFT_AVX2
// Write the index as [row (2 bits), middle, reverse(col) (2 bits)].
// Its partner is [col, reverse(middle), reverse(row)]. Exchange a pair
// of 4x4 tiles while both are hot. Diagonal tiles need just one triangle.
// n >= 8192, so the reversed counter never shifts by the word size.
template<class T>
[[gnu::target("bmi,bmi2"), gnu::noinline]] void permute_tiles(T* x, size_t n) noexcept {
    constexpr size_t reversed[] = {0, 2, 1, 3};
    const auto middle = n / 16, stride = n / 4;
    for (size_t m = 0, r = 0; m < middle; ++m) {
        if (m <= r) {
            for (size_t row = 0; row < 4; ++row) {
                auto* left = x + 2 * (row * stride + m * 4);
                auto* right = x + 2 * (r * 4 + reversed[row]);
                for (size_t col = m == r ? row + 1 : 0; col < 4; ++col)
                    swap_pair(left + 2 * reversed[col], right + 2 * col * stride);
            }
        }
        r ^= middle - (middle >> (1 + std::countr_zero(m + 1)));
    }
}

template<class T>
[[gnu::target("bmi,bmi2")]] void permute_bmi(const T* in, T* out, size_t n) noexcept {
    if (in == out && n >= 8192) return permute_tiles(out, n);
    permute(in, out, n);
}
#endif

// Decimation in time, with two initial stages fused to avoid a full pass.
// All offsets inside a group count scalars, not complex elements.
template<bool inverse, class T>
void prefix(T* x, size_t n) noexcept {
    if (n == 1) return;
    if (n == 2) {
        butterfly(x, x + 2, T{1}, T{0});
        return;
    }
    for (size_t i = 0; i < 2 * n; i += 8) {
        auto* a = x + i;
        const T ar = a[0] + a[2], ai = a[1] + a[3];
        const T br = a[0] - a[2], bi = a[1] - a[3];
        const T cr = a[4] + a[6], ci = a[5] + a[7];
        const T dr = inverse ? a[7] - a[5] : a[5] - a[7];
        const T di = inverse ? a[4] - a[6] : a[6] - a[4];
        a[0] = ar + cr; a[1] = ai + ci;
        a[2] = br + dr; a[3] = bi + di;
        a[4] = ar - cr; a[5] = ai - ci;
        a[6] = br - dr; a[7] = bi - di;
    }
}

template<bool inverse, bool normalize = false, class T>
void scalar_stage(T* __restrict__ x, const T* table, size_t n, size_t m) noexcept {
    const auto h = m / 2;
    const T scale = normalize ? T{1} / static_cast<T>(n) : T{1};
    for (size_t i = 0; i < 2 * n; i += 2 * m) {
        for (size_t j = 0; j < h; j += 2) {
            const T wr = table[h + j], wi = table[h + j + 1];
            auto* a = x + i + j;
            butterfly(a, a + m, wr, inverse ? -wi : wi);
            butterfly(a + h, a + m + h, wi, inverse ? wr : -wr);
            if constexpr (normalize) {
                for (size_t offset : {size_t{}, h, m, m + h}) {
                    a[offset] *= scale;
                    a[offset + 1] *= scale;
                }
            }
        }
    }
}

#ifdef AXON_FFT_AVX2
namespace avx2 {
constexpr bool fused = false;
#define AXON_FFT_TARGET [[gnu::target("avx2")]]
#include "fft_avx.inc"
#include "fft_stages.inc"
#undef AXON_FFT_TARGET
}
namespace avx2_fma {
constexpr bool fused = true;
#define AXON_FFT_TARGET [[gnu::target("avx2,fma")]]
#include "fft_avx.inc"
#include "fft_stages.inc"
#undef AXON_FFT_TARGET
}
#endif

#ifdef AXON_FFT_NEON
#if defined(__arm__) && !defined(__ARM_NEON) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("fpu=neon")
#endif

namespace neon {
#define AXON_FFT_TARGET
#include "fft_neon.inc"
#include "fft_stages.inc"
#undef AXON_FFT_TARGET
}
#if defined(__arm__) && !defined(__ARM_NEON) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif

template<bool inverse, size_t tile, bool normalize, class T>
void scalar_stages(T* x, const T* table, size_t n) noexcept {
    static_assert(!(tile && normalize), "test tiling and normalization separately");
    // After permutation, the first log2(tile) stages only touch the
    // corresponding tile. Later stages span multiple tiles.
    const size_t points = tile ? tile : n;
    for (size_t i = 0; i < n; i += points) {
        T* block = x + 2 * i;
        prefix<inverse>(block, points);
        for (size_t m = 8; m <= points; m *= 2) {
            if constexpr (inverse && normalize) {
                if (m == n) {
                    scalar_stage<true, true>(block, table, n, m);
                    return;
                }
            }
            scalar_stage<inverse>(block, table, points, m);
        }
    }
    if constexpr (tile) {
        for (size_t m = 2 * tile; m <= n; m *= 2)
            scalar_stage<inverse>(x, table, n, m);
    }
}

template<class T>
void normalize_inverse(T* x, size_t n) noexcept {
    const T scale = T{1} / static_cast<T>(n);
    for (size_t i = 0; i < 2 * n; ++i) x[i] *= scale;
}

template<bool inverse, Path path, bool bmi, size_t tile, bool normalize, class T>
void transform(const T* in, T* x, const T* table, size_t n) noexcept {
#ifdef AXON_FFT_AVX2
    if constexpr (bmi) permute_bmi(in, x, n);
    else
#endif
        permute(in, x, n);
#ifdef AXON_FFT_AVX2
    if constexpr (path == Path::avx2) return avx2::stages<inverse>(x, table, n);
    if constexpr (path == Path::avx2_fma) return avx2_fma::stages<inverse>(x, table, n);
#endif
#ifdef AXON_FFT_NEON
    if constexpr (path == Path::neon) return neon::stages<inverse>(x, table, n);
#endif
    scalar_stages<inverse, tile, normalize>(x, table, n);
    if constexpr (inverse && !normalize) normalize_inverse(x, n);
}

// Fold the even and odd real sequences into the two components of a
// half-length complex FFT. Each pair k, n/2-k is read before either write,
// so the forward split may reuse the output buffer as its only scratch.
template<bool inverse, Path path, class T>
void split(const T* in, T* out, const T* table, size_t n) noexcept {
    const T a = in[0], b = inverse ? in[n] : in[1];
    if constexpr (inverse) {
        out[0] = T{0.5} * (a + b);
        out[1] = T{0.5} * (a - b);
    } else {
        out[0] = a + b;
        out[n] = a - b;
        out[1] = out[n + 1] = 0;
    }
    if (n == 2) return;
    const auto h = n / 2;
    out[h] = in[h];
    out[h + 1] = -in[h + 1];
    size_t end = h;
#ifdef AXON_FFT_AVX2
    if constexpr (path == Path::avx2 || path == Path::avx2_fma) {
        // Real transforms on this path have n >= 32. Handle the partial
        // first packet separately so the middle bins and roots align.
        end = 32 / sizeof(T);
        // Keep split arithmetic non-contracted even on FMA-capable CPUs.
        avx2::split_middle<inverse>(in, out, table, n);
    }
#endif
    for (size_t j = 2; j < end; j += 2) {
        const T er = T{0.5} * (in[j] + in[n - j]);
        const T ei = T{0.5} * (in[j + 1] - in[n - j + 1]);
        const T dr = T{0.5} * (in[j] - in[n - j]);
        const T di = T{0.5} * (in[j + 1] + in[n - j + 1]);
        // Rotate the difference by -i*W (forward) or its conjugate.
        const T wr = table[h + j + 1], wi = inverse ? table[h + j] : -table[h + j];
        const T re = wr * dr - wi * di, im = wr * di + wi * dr;
        out[j] = er + re;
        out[j + 1] = ei + im;
        out[n - j] = er - re;
        out[n - j + 1] = im - ei;
    }
}

template<class T, Path path, bool bmi = false, size_t tile = 0, bool normalize = false>
void run_fft(const axon_numeric_options& o, const void* roots, const void* a,
             const void*, void* out) noexcept {
    const auto* input = static_cast<const T*>(a);
    auto* output = static_cast<T*>(out);
    const auto* table = static_cast<const T*>(roots);
    const auto n = static_cast<size_t>(o.n);
    const bool inverse = o.op == AXON_NUMERIC_IRFFT;
    if (o.op == AXON_NUMERIC_FFT) {
        transform<false, path, bmi, tile, normalize>(input, output, table, n);
    } else if (o.op == AXON_NUMERIC_IFFT) {
        transform<true, path, bmi, tile, normalize>(input, output, table, n);
    } else if (n == 1) {
        output[0] = input[0];
        if (!inverse) output[1] = 0;
    } else if (inverse) {
        split<true, path>(input, output, table, n);
        transform<true, path, bmi, tile, normalize>(output, output, table, n / 2);
    } else {
        transform<false, path, bmi, tile, normalize>(input, output, table, n / 2);
        split<false, path>(output, output, table, n);
    }
}

template<class T>
NumericKernel bind(u64 n, u32 kernel) noexcept {
#ifdef AXON_FFT_RBIT
    const char* permutation = n > 2 ? "rbit" : "none";
#else
    const char* permutation = n > 2 ? "ctz" : "none";
#endif
    switch (select<T>(n, kernel)) {
#ifdef AXON_FFT_AVX2
        case Path::avx2:
        case Path::avx2_fma: {
            const bool fused = __builtin_cpu_supports("fma");
            if (n >= 1024 && __builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2"))
                return {"avx2", "bmi1_bmi2", fused, fused ? run_fft<T, Path::avx2_fma, true>
                                                          : run_fft<T, Path::avx2, true>};
            return {"avx2", permutation, fused, fused ? run_fft<T, Path::avx2_fma>
                                                       : run_fft<T, Path::avx2>};
        }
#elif defined(AXON_FFT_NEON)
        case Path::neon:
#if defined(__aarch64__)
            return {"neon", permutation, true, run_fft<T, Path::neon>};
#else
            if constexpr (std::is_same_v<T, float>)
                return {"neon", permutation, false, run_fft<T, Path::neon>};
            return {};
#endif
#endif
        case Path::baseline:
            return {"baseline", permutation, false, run_fft<T, Path::baseline>};
        default: return {};
    }
}

template<class T>
axon::detail::FftPhases phases(bool inverse) noexcept {
    axon::detail::FftPhases result;
    result.permutation = [](void* data, const void*, size_t n) noexcept {
        auto* x = static_cast<T*>(data);
        permute(x, x, n);
    };
    if (inverse) {
        result.butterflies = [](void* data, const void* roots, size_t n) noexcept {
            scalar_stages<true, 0, false>(static_cast<T*>(data), static_cast<const T*>(roots), n);
        };
        result.normalization = [](void* data, const void*, size_t n) noexcept {
            normalize_inverse(static_cast<T*>(data), n);
        };
    } else {
        result.butterflies = [](void* data, const void* roots, size_t n) noexcept {
            scalar_stages<false, 0, false>(static_cast<T*>(data), static_cast<const T*>(roots), n);
        };
    }
    return result;
}

template<class T>
void trials(const axon_numeric_options& o, axon::detail::KernelTrials& result) noexcept {
    const auto n = o.op >= AXON_NUMERIC_RFFT ? inner_length(o.n) : o.n;
    const auto scalar = bind<T>(n, AXON_MATH_KERNEL_BASELINE);
    auto add = [&](const char* name, auto run) {
        result.entries[result.count++] = {name, scalar.permutation, false, run};
    };
    if (n > 128) add("fft_scalar_tile128", run_fft<T, Path::baseline, false, 128>);
    if (n > 256) add("fft_scalar_tile256", run_fft<T, Path::baseline, false, 256>);
    if (n > 512) add("fft_scalar_tile512", run_fft<T, Path::baseline, false, 512>);
    if ((o.op == AXON_NUMERIC_IFFT || o.op == AXON_NUMERIC_IRFFT) && n >= 8)
        add("ifft_scalar_scaled", run_fft<T, Path::baseline, false, 0, true>);
}

template<class T>
int execute(u64 n, const T* table, u64 count, T* data, u64 data_count,
            u32 inverse, u32 kernel) noexcept {
    if (int status = length_status<T>(n)) return status;
    const auto impl = bind<T>(n, kernel);
    if (!impl.run) return AXON_INTERNAL;
    if (inverse > 1) return AXON_BAD_LAYOUT;
    if (int status = buffer_status(table, count, n)) return status;
    if (int status = buffer_status(data, data_count, 2 * n)) return status;
    if (overlaps(table, count, data, data_count)) return AXON_ALIAS;
    axon_numeric_options o{};
    o.n = n; o.op = inverse ? AXON_NUMERIC_IFFT : AXON_NUMERIC_FFT;
    impl.run(o, table, data, nullptr, data);
    return AXON_OK;
}

template<class T>
int real_transform(u64 n, const T* table, u64 count, const T* input, u64 input_count,
                   T* output, u64 output_count, u32 inverse, u32 kernel) noexcept {
    if (int status = length_status<T>(n)) return status;
    const auto impl = bind<T>(inner_length(n), kernel);
    if (!impl.run) return AXON_INTERNAL;
    if (inverse > 1) return AXON_BAD_LAYOUT;
    const auto bins = 2 * (n / 2 + 1);
    if (int status = buffer_status(table, count, n)) return status;
    if (int status = buffer_status(input, input_count, inverse ? bins : n)) return status;
    if (int status = buffer_status(output, output_count, inverse ? n : bins)) return status;
    if (overlaps(table, count, input, input_count) || overlaps(table, count, output, output_count) ||
        overlaps(input, input_count, output, output_count)) return AXON_ALIAS;
    axon_numeric_options o{};
    o.n = n; o.op = inverse ? AXON_NUMERIC_IRFFT : AXON_NUMERIC_RFFT;
    impl.run(o, table, input, nullptr, output);
    return AXON_OK;
}
} // namespace

extern "C" bool axon::detail::axon_bind_fft_kernel_v1(
    const axon_numeric_options& o, NumericKernel& result, size_t size) noexcept {
    if (size != sizeof(result) || o.struct_size != sizeof(o) || o.abi_version != 1 ||
        o.op < AXON_NUMERIC_FFT || o.op > AXON_NUMERIC_IRFFT || o.inplace > 1 ||
        (o.precision != 32 && o.precision != 64)) return false;
    const bool real = o.op >= AXON_NUMERIC_RFFT;
    if (real && o.inplace) return false;
    if (o.precision == 32 ? length_status<float>(o.n) : length_status<double>(o.n)) return false;
    const auto n = real ? inner_length(o.n) : o.n;
    result = o.precision == 32 ? bind<float>(n, o.kernel) : bind<double>(n, o.kernel);
    return result.run != nullptr;
}

extern "C" bool axon::detail::axon_fft_trials_v1(
    const axon_numeric_options& o, KernelTrials& result, size_t size) noexcept {
    NumericKernel reference;
    if (size != sizeof(result) || o.kernel || !axon_bind_fft_kernel_v1(o, reference, sizeof(reference)))
        return false;
    result = {};
    if (o.precision == 32) trials<float>(o, result);
    else trials<double>(o, result);
    return true;
}

extern "C" bool axon::detail::axon_fft_phases_v1(
    const axon_numeric_options& o, FftPhases& result, size_t size) noexcept {
    NumericKernel reference;
    if (size != sizeof(result) || !o.inplace || o.kernel != AXON_MATH_KERNEL_BASELINE ||
        !axon_bind_fft_kernel_v1(o, reference, sizeof(reference))) return false;
    const bool inverse = o.op == AXON_NUMERIC_IFFT;
    result = o.precision == 32 ? phases<float>(inverse) : phases<double>(inverse);
    return true;
}

extern "C" {
int32_t axon_math_fft_prepare_f32(u64 n, float* twiddles, u64 count) noexcept {
    return prepare(n, twiddles, count);
}
int32_t axon_math_fft_prepare_f64(u64 n, double* twiddles, u64 count) noexcept {
    return prepare(n, twiddles, count);
}
int32_t axon_math_fft_f32(u64 n, const float* twiddles, u64 count, float* data,
                             u64 data_count, u32 inverse, u32 kernel) noexcept {
    return execute(n, twiddles, count, data, data_count, inverse, kernel);
}
int32_t axon_math_fft_f64(u64 n, const double* twiddles, u64 count, double* data,
                             u64 data_count, u32 inverse, u32 kernel) noexcept {
    return execute(n, twiddles, count, data, data_count, inverse, kernel);
}
const char* axon_math_fft_path_f32(u64 n, u32 kernel) noexcept {
    return path_name<float>(n, kernel);
}
const char* axon_math_fft_path_f64(u64 n, u32 kernel) noexcept {
    return path_name<double>(n, kernel);
}
int32_t axon_math_rfft_f32(u64 n, const float* twiddles, u64 count, const float* input,
                              u64 input_count, float* output, u64 output_count, u32 inverse, u32 kernel) noexcept {
    return real_transform(n, twiddles, count, input, input_count, output, output_count, inverse, kernel);
}
int32_t axon_math_rfft_f64(u64 n, const double* twiddles, u64 count, const double* input,
                              u64 input_count, double* output, u64 output_count, u32 inverse, u32 kernel) noexcept {
    return real_transform(n, twiddles, count, input, input_count, output, output_count, inverse, kernel);
}
const char* axon_math_rfft_path_f32(u64 n, u32 kernel) noexcept {
    return path_name<float>(n, kernel, true);
}
const char* axon_math_rfft_path_f64(u64 n, u32 kernel) noexcept {
    return path_name<double>(n, kernel, true);
}
} // extern "C"

AXON_C_ALIAS(axon_math_fft_prepare_f32_v1, axon_math_fft_prepare_f32);
AXON_C_ALIAS(axon_math_fft_prepare_f64_v1, axon_math_fft_prepare_f64);
AXON_C_ALIAS(axon_math_fft_f32_v1, axon_math_fft_f32);
AXON_C_ALIAS(axon_math_fft_f64_v1, axon_math_fft_f64);
AXON_C_ALIAS(axon_math_rfft_f32_v1, axon_math_rfft_f32);
AXON_C_ALIAS(axon_math_rfft_f64_v1, axon_math_rfft_f64);
AXON_C_ALIAS(axon_math_fft_path_f32_v1, axon_math_fft_path_f32);
AXON_C_ALIAS(axon_math_fft_path_f64_v1, axon_math_fft_path_f64);
AXON_C_ALIAS(axon_math_rfft_path_f32_v1, axon_math_rfft_path_f32);
AXON_C_ALIAS(axon_math_rfft_path_f64_v1, axon_math_rfft_path_f64);
