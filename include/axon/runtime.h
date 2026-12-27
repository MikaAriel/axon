/* Optional C bridge. All lengths/counts are in elements unless named bytes.
 * Initialize once before sharing. The caller must join all users before
 * destroy. Shape, job, seed and array storage is borrowed for a call only. */
#ifndef AXON_RUNTIME_H
#define AXON_RUNTIME_H
#include "math.h"
#include "abi/runtime.h"

#ifdef __cplusplus
extern "C" {
#define AXON_RT_NOEXCEPT noexcept
#else
#define AXON_RT_NOEXCEPT
#endif

/* Use base for profile, backend, shapes and calibration settings. Managed
 * memory has a hard limit only when managed is set. NULL options select
 * the same defaults as AXON_RUNTIME_OPTIONS_INIT. */
#define AXON_RUNTIME_OPTIONS_INIT \
    { sizeof(axon_runtime_options), 2, \
      { sizeof(axon_runtime_base_options), 1, 0, 0, 0, 0, 0, 4u * 1024u * 1024u, 0 }, \
      0, 0, 0, 0, 0, 0 }
#define AXON_BUDGET_STATS_INIT { sizeof(axon_budget_stats), 2, 0, 0, 0, 0, 0 }

int32_t axon_runtime_create(const axon_runtime_options*, axon_runtime**) AXON_RT_NOEXCEPT;
/* Skip integer-only tuning. Reject explicit i64 shapes and required oneTBB. */
int32_t axon_runtime_create_numeric(const axon_runtime_options*, axon_runtime**) AXON_RT_NOEXCEPT;
int32_t axon_runtime_budget(const axon_runtime*, axon_budget_stats*) AXON_RT_NOEXCEPT;

/* Fixed, zero-initialized native leases. A lease keeps its pool alive
 * after pool/runtime destruction. Release exactly once after all views. */
int32_t axon_buffer_pool_create(const axon_runtime*, uint64_t block_bytes, uint64_t slots,
    axon_buffer_pool**) AXON_RT_NOEXCEPT;
void axon_buffer_pool_destroy(axon_buffer_pool*) AXON_RT_NOEXCEPT;
int32_t axon_buffer_acquire(axon_buffer_pool*, uint64_t bytes, axon_buffer_lease**,
    void** data) AXON_RT_NOEXCEPT;
void axon_buffer_release(axon_buffer_lease*) AXON_RT_NOEXCEPT;

void axon_runtime_destroy(axon_runtime *runtime) AXON_RT_NOEXCEPT;
const char *axon_runtime_math_build_id(void) AXON_RT_NOEXCEPT;
/* Returns a borrowed static name, or NULL on error. Threads is the planned
 * upper bound. Unregistered shapes use the ordinary single-thread plan. */
const char *axon_runtime_path(const axon_runtime *runtime,
    const axon_shape *shape, uint32_t *threads) AXON_RT_NOEXCEPT;
int32_t axon_runtime_fill(const axon_runtime *runtime,
    const axon_i64_view *input, const int64_t *seed, uint64_t seed_count,
    int64_t *output, uint64_t output_count) AXON_RT_NOEXCEPT;
int32_t axon_runtime_fill_batch(const axon_runtime *runtime,
    const axon_math_job *jobs, uint64_t count) AXON_RT_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef AXON_RT_NOEXCEPT
#endif
