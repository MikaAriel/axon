/* Synchronous positive-value forward fill. All lengths are element
 * counts unless named *_bytes. v1 accepts native-endian signed int64 values. */
#ifndef AXON_MATH_H
#define AXON_MATH_H

#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#define AXON_NOEXCEPT noexcept
#else
#define AXON_NOEXCEPT
#endif

typedef struct axon_i64_view_v1 {
    uint32_t struct_size;
    uint32_t abi_version;
    const int64_t *data;
    uint64_t extent_bytes;
    uint64_t rows;
    uint64_t cols;
    uint64_t row_stride_bytes;
    uint64_t col_stride_bytes;
} axon_i64_view_v1;

enum {
    AXON_OK = 0, AXON_BAD_ABI = 1, AXON_BAD_LAYOUT = 2, AXON_OVERFLOW = 3,
    AXON_ALIAS = 4, AXON_INTERNAL = 5
};

/* Per column, each positive value replaces the last. Before the first, use
 * a positive seed or zero. The seed row is not part of the output.
 * No allocation or retained pointer. Optional seed is NULL with count zero
 * or a contiguous vector of cols entries. Output is a disjoint row-major
 * buffer with exactly rows * cols elements. On error discard the output. */
int32_t axon_math_fill_forward_positive_i64_v1(
    const axon_i64_view_v1 *input,
    const int64_t *seed, uint64_t seed_count,
    int64_t *output, uint64_t output_count) AXON_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef AXON_NOEXCEPT
#endif
