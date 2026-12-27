/* Prepared numeric operations. Plan creation may load modules, benchmark,
 * and allocate storage. Execution never re-tunes or retries. All data
 * counts and row strides are in real scalars, including complex arrays. */
#ifndef AXON_NUMERIC_H
#define AXON_NUMERIC_H
#include "runtime.h"
#include "abi/numeric.h"

#ifdef __cplusplus
extern "C" {
#define AXON_NUM_NOEXCEPT noexcept
#else
#define AXON_NUM_NOEXCEPT
#endif

/* Set op, precision and dimensions before creating a plan. */
#define AXON_NUMERIC_OPTIONS_INIT \
    { sizeof(axon_numeric_options), 1, 0, 0, AXON_NUMERIC_AUTO, AXON_MATH_KERNEL_AUTO, \
      0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0 }
#define AXON_NUMERIC_LAYOUT_INIT { sizeof(axon_numeric_layout), 2, 64, 64, 64 }

/* Optional offsets modulo 64 tune plan selection. 64 means unspecified. */
int32_t axon_numeric_create_with_layout(const axon_runtime*, const axon_numeric_options*,
    const axon_numeric_layout*, axon_numeric_plan**) AXON_NUM_NOEXCEPT;

/* The initialized runtime is borrowed only during creation. On failure
 * *out is NULL. Stop all calls before destroying a plan. */
int32_t axon_numeric_create(const axon_runtime *runtime,
    const axon_numeric_options *options, axon_numeric_plan **out) AXON_NUM_NOEXCEPT;
void axon_numeric_destroy(axon_numeric_plan *plan) AXON_NUM_NOEXCEPT;
/* FFT uses NULL,0 for B. Complex in-place transforms require a == out.
 * Other outputs must be packed and disjoint. Discard output on compute errors.
 * AXON_NUMERIC_BUSY means the CPU allowance was unavailable. No output was written. */
int32_t axon_numeric_execute(const axon_numeric_plan *plan,
    const void *a, uint64_t a_count, const void *b, uint64_t b_count,
    void *out, uint64_t out_count) AXON_NUM_NOEXCEPT;
/* Borrowed UTF-8 JSON string, valid until plan destruction. */
const char *axon_numeric_diagnostics(const axon_numeric_plan *plan) AXON_NUM_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef AXON_NUM_NOEXCEPT
#endif
