/* Optional C bridge. All lengths/counts are in elements unless named bytes.
 * Initialize once before sharing. The caller must join all users before
 * destroy. Shape, job, seed and array storage is borrowed for a call only. */
#ifndef AXON_ABI_RUNTIME_H
#define AXON_ABI_RUNTIME_H
#include "math.h"
#ifdef __cplusplus
extern "C" {
#define AXON_RT_NOEXCEPT noexcept
#else
#define AXON_RT_NOEXCEPT
#endif
typedef struct axon_runtime_v1 axon_runtime_v1;

typedef struct axon_shape_v1 {
    uint64_t rows, cols, row_stride_bytes, col_stride_bytes;
    uint32_t seeded, batch; /* 0 or 1 for seeded, at least 1 for batch */
} axon_shape_v1;

typedef struct axon_math_job_v1 {
    axon_i64_view_v1 input;
    const int64_t *seed;
    uint64_t seed_count;
    int64_t *output;
    uint64_t output_count;
} axon_math_job_v1;

typedef struct axon_runtime_options_v1 {
    uint32_t struct_size, abi_version;
    uint32_t backend;      /* 0 auto, 1 serial, 2 require oneTBB */
    uint32_t max_threads;  /* 0 auto */
    uint32_t profile;      /* 0 balanced, 1 embedded, 2 latency, 3 throughput */
    uint32_t shape_count;  /* 0 uses standard presets, otherwise 1..8 */
    const axon_shape_v1 *shapes;
    uint64_t calibration_budget_bytes; /* 0 disables calibration */
    const char *cache_directory;       /* NULL disables profile files */
} axon_runtime_options_v1;

/* v2 keeps the v1 sizes and destroy/execute functions intact. Zero is
 * a valid hard limit when managed is set. Time limits are cooperative. */
typedef struct axon_runtime_options_v2 {
    uint32_t struct_size, abi_version;
    axon_runtime_options_v1 base;
    uint64_t managed_budget_bytes, expected_calls, prepare_budget_us;
    uint32_t managed, cache_only, tune_kernels;
} axon_runtime_options_v2;
typedef struct axon_budget_stats_v2 {
    uint32_t struct_size, abi_version;
    uint64_t limit_bytes, reserved_bytes, peak_bytes, failures, last_shortfall_bytes;
} axon_budget_stats_v2;
enum { AXON_POOL_EXHAUSTED = 7 };
int32_t axon_runtime_create_v2(const axon_runtime_options_v2*, axon_runtime_v1**) AXON_RT_NOEXCEPT;
/* Skip integer-only tuning. Reject explicit i64 shapes and required oneTBB. */
int32_t axon_runtime_create_numeric_v2(const axon_runtime_options_v2*, axon_runtime_v1**) AXON_RT_NOEXCEPT;
int32_t axon_runtime_budget_v2(const axon_runtime_v1*, axon_budget_stats_v2*) AXON_RT_NOEXCEPT;

/* Fixed, zero-initialized native leases. A lease keeps its pool alive
 * after pool/runtime destruction. Release exactly once after all views. */
typedef struct axon_buffer_pool_v2 axon_buffer_pool_v2;
typedef struct axon_buffer_lease_v2 axon_buffer_lease_v2;
int32_t axon_buffer_pool_create_v2(const axon_runtime_v1*, uint64_t block_bytes, uint64_t slots,
    axon_buffer_pool_v2**) AXON_RT_NOEXCEPT;
void axon_buffer_pool_destroy_v2(axon_buffer_pool_v2*) AXON_RT_NOEXCEPT;
int32_t axon_buffer_acquire_v2(axon_buffer_pool_v2*, uint64_t bytes, axon_buffer_lease_v2**,
    void** data) AXON_RT_NOEXCEPT;
void axon_buffer_release_v2(axon_buffer_lease_v2*) AXON_RT_NOEXCEPT;

/* Returns AXON_OK or a math.h error code. NULL options selects defaults. */
int32_t axon_runtime_create_v1(const axon_runtime_options_v1 *options,
                                axon_runtime_v1 **out) AXON_RT_NOEXCEPT;
void axon_runtime_destroy_v1(axon_runtime_v1 *runtime) AXON_RT_NOEXCEPT;
const char *axon_runtime_math_build_id_v1(void) AXON_RT_NOEXCEPT;
/* Returns a borrowed static name, or NULL on error. Threads is the planned
 * upper bound. Unregistered shapes use the ordinary single-thread plan. */
const char *axon_runtime_path_v1(const axon_runtime_v1 *runtime,
    const axon_shape_v1 *shape, uint32_t *threads) AXON_RT_NOEXCEPT;
int32_t axon_runtime_fill_v1(const axon_runtime_v1 *runtime,
    const axon_i64_view_v1 *input, const int64_t *seed, uint64_t seed_count,
    int64_t *output, uint64_t output_count) AXON_RT_NOEXCEPT;
int32_t axon_runtime_fill_batch_v1(const axon_runtime_v1 *runtime,
    const axon_math_job_v1 *jobs, uint64_t count) AXON_RT_NOEXCEPT;

/* The public names share the existing layout and C++ type identity. */
typedef axon_runtime_v1 axon_runtime;
typedef axon_shape_v1 axon_shape;
typedef axon_math_job_v1 axon_math_job;
typedef axon_runtime_options_v1 axon_runtime_base_options;
typedef axon_runtime_options_v2 axon_runtime_options;
typedef axon_budget_stats_v2 axon_budget_stats;
typedef axon_buffer_pool_v2 axon_buffer_pool;
typedef axon_buffer_lease_v2 axon_buffer_lease;

#ifdef __cplusplus
}
#endif
#undef AXON_RT_NOEXCEPT
#endif
