/* Prepared numeric operations. Plan creation may load modules, benchmark,
 * and allocate storage. Execution never re-tunes or retries. All data
 * counts and row strides are in real scalars, including complex arrays. */
#ifndef AXON_ABI_NUMERIC_H
#define AXON_ABI_NUMERIC_H
#include "runtime.h"
#ifdef __cplusplus
extern "C" {
#define AXON_NUM_NOEXCEPT noexcept
#else
#define AXON_NUM_NOEXCEPT
#endif

typedef struct axon_numeric_plan_v1 axon_numeric_plan_v1;
enum {
    AXON_NUMERIC_AUTO = 0, AXON_NUMERIC_AXON = 1,
    AXON_NUMERIC_OPENBLAS = 2, AXON_NUMERIC_ONEMKL = 3
};
enum {
    AXON_NUMERIC_MATMUL = 1, AXON_NUMERIC_FFT, AXON_NUMERIC_IFFT,
    AXON_NUMERIC_RFFT, AXON_NUMERIC_IRFFT
};
enum { AXON_NUMERIC_UNAVAILABLE = 6, AXON_NUMERIC_BUSY = 8 };

typedef struct axon_numeric_options_v1 {
    uint32_t struct_size, abi_version;
    uint32_t op, precision;       /* 32 or 64 */
    uint32_t provider, kernel;    /* AXON_NUMERIC_*, AXON_MATH_KERNEL_* */
    uint32_t inplace, axon_only;  /* flags 0 or 1. axon_only forbids module loading */
    uint32_t vendor_threads;      /* 1 by default. >1 only for explicit threaded oneMKL matmul */
    uint32_t slots;               /* concurrent descriptors 1..64, 0 defaults to 1 */
    uint64_t m, n, k, lda, ldb;   /* FFT uses n only. 0 lda/ldb selects packed rows */
    void *twiddles;              /* optional writable n-scalar AXON FFT table */
    uint64_t twiddle_count;       /* keep alive and unmodified until plan destruction */
} axon_numeric_options_v1;

/* Byte offsets modulo 64 of the expected data starts. 64 means unknown.
 * Hints affect calibration only. Execute still validates actual storage. */
typedef struct axon_numeric_layout_v2 {
    uint32_t struct_size, abi_version; /* sizeof(this struct), 2 */
    uint32_t a_mod64, b_mod64, out_mod64;
} axon_numeric_layout_v2;
int32_t axon_numeric_create_v2(const axon_runtime_v1*, const axon_numeric_options_v1*,
    const axon_numeric_layout_v2*, axon_numeric_plan_v1**) AXON_NUM_NOEXCEPT;

/* The initialized runtime is borrowed only during creation. On failure
 * *out is NULL. Stop all calls before destroying a plan. */
int32_t axon_numeric_create_v1(const axon_runtime_v1 *runtime,
    const axon_numeric_options_v1 *options, axon_numeric_plan_v1 **out) AXON_NUM_NOEXCEPT;
void axon_numeric_destroy_v1(axon_numeric_plan_v1 *plan) AXON_NUM_NOEXCEPT;
/* FFT uses NULL,0 for B. Complex in-place transforms require a == out.
 * Other outputs must be packed and disjoint. Discard output on compute errors.
 * AXON_NUMERIC_BUSY means the CPU allowance was unavailable. No output was written. */
int32_t axon_numeric_execute_v1(const axon_numeric_plan_v1 *plan,
    const void *a, uint64_t a_count, const void *b, uint64_t b_count,
    void *out, uint64_t out_count) AXON_NUM_NOEXCEPT;
/* Borrowed UTF-8 JSON string, valid until plan destruction. */
const char *axon_numeric_diagnostics_v1(const axon_numeric_plan_v1 *plan) AXON_NUM_NOEXCEPT;

/* The public names share the existing layout and C++ type identity. */
typedef axon_numeric_plan_v1 axon_numeric_plan;
typedef axon_numeric_options_v1 axon_numeric_options;
typedef axon_numeric_layout_v2 axon_numeric_layout;

#ifdef __cplusplus
}
#endif
#undef AXON_NUM_NOEXCEPT
#endif
