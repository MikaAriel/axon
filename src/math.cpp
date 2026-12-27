#include "c_alias.hpp"
#include <axon/math/kernel.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define AXON_MATH_AVX2
#elif defined(__linux__) && (defined(__arm__) || defined(__aarch64__))
// GCC can target NEON locally in an ARMv7 hard-float build whose ordinary
// functions use only VFP. Other compilers need NEON intrinsics in the target.
#if defined(__ARM_NEON) || (defined(__arm__) && defined(__ARM_PCS_VFP) && \
    __ARM_ARCH >= 7 && defined(__GNUC__) && !defined(__clang__))
#define AXON_MATH_NEON
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#endif

namespace {
using axon::math::Kernel;
using u64 = std::uint64_t;
using i64 = std::int64_t;
constexpr u64 width = sizeof(i64);
constexpr u64 limit = std::numeric_limits<u64>::max();

bool aligned(const void* ptr, std::size_t alignment) noexcept {
    return ptr && reinterpret_cast<std::uintptr_t>(ptr) % alignment == 0;
}

bool fits(const void* ptr, u64 bytes) noexcept {
    return bytes <= std::numeric_limits<std::ptrdiff_t>::max() &&
           bytes <= std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(ptr);
}

// Called only for ranges whose end addresses have been checked.
bool overlaps(const void* a, u64 a_bytes, const void* b, u64 b_bytes) noexcept {
    const auto first = reinterpret_cast<std::uintptr_t>(a);
    const auto second = reinterpret_cast<std::uintptr_t>(b);
    return first < second + b_bytes && second < first + a_bytes;
}

// C ABI callers guarantee live allocations. Validate the layout before any
// store, including the padding between the first and last strided elements.
int32_t validate(const axon_i64_view* input, const i64* seed, u64 seed_count,
                 i64* output, u64 output_count) noexcept {
    if (!aligned(input, alignof(axon_i64_view))) return AXON_BAD_ABI;
    if (!fits(input, sizeof(*input))) return AXON_OVERFLOW;
    const auto& v = *input;
    if (v.struct_size != sizeof(v) || v.abi_version != 1) return AXON_BAD_ABI;
    if (!v.rows || !v.cols || !v.row_stride_bytes || !v.col_stride_bytes ||
        v.row_stride_bytes % width || v.col_stride_bytes % width ||
        !aligned(v.data, alignof(i64)) || !aligned(output, alignof(i64)) ||
        (seed ? (seed_count != v.cols || !aligned(seed, alignof(i64))) : seed_count != 0))
        return AXON_BAD_LAYOUT;

    if (v.cols > limit / width / v.rows ||
        v.cols - 1 > (limit - width) / v.col_stride_bytes)
        return AXON_OVERFLOW;
    const u64 row_bytes = (v.cols - 1) * v.col_stride_bytes + width;
    if (v.rows - 1 > (limit - row_bytes) / v.row_stride_bytes) return AXON_OVERFLOW;
    const u64 span = (v.rows - 1) * v.row_stride_bytes + row_bytes;
    if (v.row_stride_bytes < row_bytes || v.extent_bytes < span || output_count != v.rows * v.cols)
        return AXON_BAD_LAYOUT;
    const u64 output_bytes = output_count * width;
    if (!fits(v.data, v.extent_bytes) || !fits(output, output_bytes) ||
        (seed && !fits(seed, seed_count * width))) return AXON_OVERFLOW;
    if (overlaps(output, output_bytes, v.data, span) ||
        overlaps(output, output_bytes, input, sizeof(*input)) ||
        (seed && overlaps(output, output_bytes, seed, seed_count * width)))
        return AXON_ALIAS;
    return AXON_OK;
}

// Validation proves each destination row is disjoint from the input, seed
// and previous row. The two read-only sources may overlap. Only columns are
// independent, and neither the row starts nor the tail need SIMD alignment.
[[gnu::always_inline]] inline void fill_contiguous(
    const axon_i64_view& v, const i64* seed, i64* __restrict__ output) noexcept {
    const u64 cols = v.cols;
    const u64 pitch = v.row_stride_bytes / width;
    for (u64 col = 0; col < cols; ++col) {
        const i64 value = v.data[col];
        const i64 prior = seed ? seed[col] : 0;
        output[col] = value > 0 ? value : (prior > 0 ? prior : 0);
    }
    for (u64 t = 1; t < v.rows; ++t) {
        const auto* row = v.data + t * pitch;
        auto* dest = output + t * cols;
        const auto* previous = dest - cols;
        for (u64 col = 0; col < cols; ++col) {
            const i64 value = row[col];
            const i64 prior = previous[col];
            dest[col] = value > 0 ? value : prior;
        }
    }
}

#ifdef AXON_MATH_AVX2
// Inline the same C++ loops into an AVX2-only function. The dispatcher and
// the ordinary kernel retain the build's baseline instruction set.
[[gnu::target("avx2")]] void fill_contiguous_avx2(
    const axon_i64_view& v, const i64* seed, i64* output) noexcept {
    fill_contiguous(v, seed, output);
}
#endif

#ifdef AXON_MATH_NEON
#if defined(__arm__) && !defined(__ARM_NEON) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("fpu=neon")
#endif
[[gnu::always_inline]] inline int64x2_t neon_carry(int64x2_t value, int64x2_t prior) noexcept {
#if defined(__aarch64__)
    const auto nonpositive = vclezq_s64(value);
#else
    // ARMv7 NEON has no signed 64-bit comparison. The top bit of
    // ((x - 1) | x) tests x <= 0 with unsigned wrap, even at INT64_MIN.
    const auto bits = vreinterpretq_u64_s64(value);
    const auto sign = vorrq_u64(vsubq_u64(bits, vdupq_n_u64(1)), bits);
    const auto nonpositive = vreinterpretq_u64_s64(
        vshrq_n_s64(vreinterpretq_s64_u64(sign), 63));
#endif
    return vbslq_s64(nonpositive, prior, value);
}

template<bool first>
[[gnu::always_inline]] inline void neon_row(const i64* row, const i64* previous,
                                            i64* dest, std::size_t cols) noexcept {
    std::size_t col = 0;
    for (; col + 1 < cols; col += 2) {
        auto prior = first && !previous ? vdupq_n_s64(0) : vld1q_s64(previous + col);
        if constexpr (first) prior = vbicq_s64(prior, vshrq_n_s64(prior, 63));
        vst1q_s64(dest + col, neon_carry(vld1q_s64(row + col), prior));
    }
    if (col < cols) {
        const i64 prior = first && !previous ? 0 : previous[col];
        dest[col] = row[col] > 0 ? row[col] : (first && prior < 0 ? 0 : prior);
    }
}

// Keep this variant out of the ordinary dispatcher, including on AArch64.
[[gnu::noinline]] void fill_contiguous_neon(
    const axon_i64_view& v, const i64* seed, i64* __restrict__ output) noexcept {
    // Validation bounds the accessed spans by PTRDIFF_MAX, including on ARMv7.
    const std::size_t rows = v.rows, cols = v.cols;
    const std::size_t pitch = v.row_stride_bytes / width;
    // Only the seed can be negative. Handle it once, then carry each pair
    // of columns through two rows without reloading the intermediate result.
    neon_row<true>(v.data, seed, output, cols);
    std::size_t t = 1;
    for (; t + 1 < rows; t += 2) {
        auto* dest = output + t * cols;
        const auto* row = v.data + t * pitch;
        const auto* previous = dest - cols;
        std::size_t col = 0;
#if defined(__aarch64__) && defined(__GNUC__)
        // Two independent pairs amortize the loop on AArch64. The same
        // unroll increases address arithmetic on ARMv7 with GCC 13.
#pragma GCC unroll 2
#endif
        for (; col + 1 < cols; col += 2) {
            const auto prior = vld1q_s64(previous + col);
            const auto a = neon_carry(vld1q_s64(row + col), prior);
            const auto b = neon_carry(vld1q_s64(row + pitch + col), a);
            vst1q_s64(dest + col, a);
            vst1q_s64(dest + cols + col, b);
        }
        if (col < cols) {
            const i64 a = row[col] > 0 ? row[col] : previous[col];
            dest[col] = a;
            dest[cols + col] = row[pitch + col] > 0 ? row[pitch + col] : a;
        }
    }
    if (t < rows) {
        auto* dest = output + t * cols;
        neon_row<false>(v.data + t * pitch, dest - cols, dest, cols);
    }
}
#if defined(__arm__) && !defined(__ARM_NEON) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif

bool has_kernel(Kernel kernel, [[maybe_unused]] bool check_cpu = true) noexcept {
    switch (kernel) {
        case Kernel::baseline:
        case Kernel::mask: return true;
#ifdef AXON_MATH_AVX2
        case Kernel::avx2: return !check_cpu || __builtin_cpu_supports("avx2");
#elif defined(AXON_MATH_NEON)
#if defined(__aarch64__)
        case Kernel::neon: return !check_cpu || (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#else
        case Kernel::neon: return !check_cpu || (getauxval(AT_HWCAP) & HWCAP_NEON) != 0;
#endif
#endif
        default: return false;
    }
}

Kernel default_kernel() noexcept {
    return has_kernel(Kernel::avx2) ? Kernel::avx2 : Kernel::baseline;
}

// The caller checks kernel availability. Use one layout decision for execution
// and diagnostics so that a selected SIMD kernel never mislabels strided data.
enum class Path { baseline, avx2, neon, mask, strided, invalid };
constexpr u64 mask_step = 5;

Path select_path(Kernel kernel, u64 stride) noexcept {
    if (!stride || stride % width) return Path::invalid;
    if (stride == width) {
        if (kernel == Kernel::avx2) return Path::avx2;
        if (kernel == Kernel::neon) return Path::neon;
        return Path::baseline;
    }
    if (kernel == Kernel::mask && stride == mask_step * width) return Path::mask;
    return Path::strided;
}

const char* path_name(Path path) noexcept {
    switch (path) {
        case Path::baseline: return "baseline";
        case Path::avx2: return "avx2";
        case Path::neon: return "neon";
        case Path::mask: return "mask";
        case Path::strided: return "strided";
        default: return "invalid";
    }
}

template<bool masked>
inline i64 carry(i64 value, i64 prior) noexcept {
    if constexpr (masked) {
        // Only negate 0 or 1, never the input (which can be INT64_MIN).
        const i64 mask = -i64(value > 0);
        return (value & mask) | (prior & ~mask);
    }
    return value > 0 ? value : prior;
}

template<bool masked>
void fill_strided(const axon_i64_view& v, const i64* seed, i64* output) noexcept {
    const u64 step = masked ? mask_step : v.col_stride_bytes / width;
    for (u64 col = 0; col < v.cols; ++col) {
        const i64 value = v.data[col * step];
        const i64 prior = seed ? carry<masked>(seed[col], 0) : 0;
        output[col] = carry<masked>(value, prior);
    }
    // The preceding output row is already nonnegative.
    for (u64 t = 1; t < v.rows; ++t) {
        const auto* row = v.data + t * (v.row_stride_bytes / width);
        auto* dest = output + t * v.cols;
        const auto* previous = dest - v.cols;
        for (u64 col = 0; col < v.cols; ++col)
            dest[col] = carry<masked>(row[col * step], previous[col]);
    }
}

int32_t run(Kernel kernel, const axon_i64_view* input, const i64* seed, u64 seed_count,
            i64* output, u64 output_count) noexcept {
    const auto status = validate(input, seed, seed_count, output, output_count);
    if (status != AXON_OK) return status;
    const auto& v = *input;
    switch (select_path(kernel, v.col_stride_bytes)) {
#ifdef AXON_MATH_AVX2
        case Path::avx2: fill_contiguous_avx2(v, seed, output); break;
#elif defined(AXON_MATH_NEON)
        case Path::neon: fill_contiguous_neon(v, seed, output); break;
#endif
        case Path::baseline: fill_contiguous(v, seed, output); break;
        case Path::strided: fill_strided<false>(v, seed, output); break;
        case Path::mask: fill_strided<true>(v, seed, output); break;
        default: return AXON_INTERNAL;
    }
    return AXON_OK;
}
}  // namespace

namespace axon::math {
Kernel preferred() noexcept {
    return default_kernel();
}

bool supported(Kernel kernel) noexcept {
    return has_kernel(kernel);
}

const char* path(Kernel kernel, u64 stride) noexcept {
    return has_kernel(kernel) ? path_name(select_path(kernel, stride)) : "invalid";
}

int32_t validate(const axon_i64_view* input, const i64* seed, u64 seed_count,
                 i64* output, u64 output_count) noexcept {
    return ::validate(input, seed, seed_count, output, output_count);
}

int32_t fill_forward(Kernel kernel, const axon_i64_view* input, const i64* seed,
                     u64 seed_count, i64* output, u64 output_count) noexcept {
    if (!has_kernel(kernel)) return AXON_INTERNAL;
    return run(kernel, input, seed, seed_count, output, output_count);
}
}  // namespace axon::math

extern "C" const char* axon_math_build_id() noexcept {
#ifdef AXON_MATH_BUILD_ID
    return AXON_MATH_BUILD_ID;
#else
    return "unknown";
#endif
}

extern "C" uint32_t axon_math_kernels(uint32_t available) noexcept {
    if (available > 1) return 0;
    uint32_t bits = AXON_MATH_KERNEL_BASELINE | AXON_MATH_KERNEL_MASK;
    if (has_kernel(Kernel::avx2, available)) bits |= AXON_MATH_KERNEL_AVX2;
    if (has_kernel(Kernel::neon, available)) bits |= AXON_MATH_KERNEL_NEON;
    return bits;
}

extern "C" const char* axon_math_path(u64 stride) noexcept {
    return path_name(select_path(default_kernel(), stride));
}

extern "C" int32_t axon_math_fill_forward_positive_i64(
    const axon_i64_view* input, const i64* seed, u64 seed_count,
    i64* output, u64 output_count) noexcept {
    return run(default_kernel(), input, seed, seed_count, output, output_count);
}

AXON_C_ALIAS(axon_math_kernels_v1, axon_math_kernels);
AXON_C_ALIAS(axon_math_fill_forward_positive_i64_v1, axon_math_fill_forward_positive_i64);
AXON_C_ALIAS(axon_math_build_id_v1, axon_math_build_id);
AXON_C_ALIAS(axon_math_path_v1, axon_math_path);
