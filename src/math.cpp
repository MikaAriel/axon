#include <axon/math.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace {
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
int32_t validate(const axon_i64_view_v1* input, const i64* seed, u64 seed_count,
                 i64* output, u64 output_count) noexcept {
    if (!aligned(input, alignof(axon_i64_view_v1))) return AXON_BAD_ABI;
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
    const axon_i64_view_v1& v, const i64* seed, i64* __restrict__ output) noexcept {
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

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Inline the same C++ loops into an AVX2-only function. The dispatcher and
// the ordinary kernel retain the build's baseline instruction set.
[[gnu::target("avx2")]] void fill_contiguous_avx2(
    const axon_i64_view_v1& v, const i64* seed, i64* output) noexcept {
    fill_contiguous(v, seed, output);
}
#endif
}  // namespace

extern "C" int32_t axon_math_fill_forward_positive_i64_v1(
    const axon_i64_view_v1* input, const i64* seed, u64 seed_count,
    i64* output, u64 output_count) noexcept {
    const auto status = validate(input, seed, seed_count, output, output_count);
    if (status != AXON_OK) return status;
    const auto& v = *input;
    if (v.col_stride_bytes == width) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("avx2")) {
            fill_contiguous_avx2(v, seed, output);
            return AXON_OK;
        }
#endif
        fill_contiguous(v, seed, output);
        return AXON_OK;
    }
    const u64 step = v.col_stride_bytes / width;
    for (u64 col = 0; col < v.cols; ++col) {
        const i64 value = v.data[col * step];
        output[col] = value > 0 ? value : (seed && seed[col] > 0 ? seed[col] : 0);
    }
    // The preceding output row is already nonnegative.
    for (u64 t = 1; t < v.rows; ++t) {
        const auto* row = v.data + t * (v.row_stride_bytes / width);
        auto* dest = output + t * v.cols;
        const auto* previous = dest - v.cols;
        for (u64 col = 0; col < v.cols; ++col) {
            const i64 value = row[col * step];
            dest[col] = value > 0 ? value : previous[col];
        }
    }
    return AXON_OK;
}
