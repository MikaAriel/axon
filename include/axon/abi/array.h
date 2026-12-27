#ifndef AXON_ABI_ARRAY_H
#define AXON_ABI_ARRAY_H
#include "numeric.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The context copies the initialized runtime. All borrowed payloads remain owned
 * by the caller until their last use. Operations complete before returning. */
typedef struct axon_arrays_v1 axon_arrays_v1;
typedef struct axon_array_v1 axon_array_v1;
typedef struct axon_array_plan_v1 axon_array_plan_v1;
typedef struct axon_array_config_v1 {
    uint32_t struct_size, abi_version;
    int32_t device; /* -2 auto, -1 CPU, >=0 CUDA ordinal */
    uint32_t copy_never, latency_sms;
    uint64_t pinned_bytes, device_bytes, chunk_bytes; /* UINT64_MAX for unlimited */
} axon_array_config_v1;
typedef struct axon_array_desc_v1 {
    void *data;
    uint64_t bytes, rows, columns, stride; /* stride in logical elements, vector N x 1 */
    uint32_t precision, complex_data; /* real precision in bits */
    int32_t device; /* -1 host (including pinned), >=0 CUDA */
    uint32_t writable;
} axon_array_desc_v1;
/* Pointer factories return NULL on error. Retrieve detail immediately on this thread. */
const char *axon_array_error_v1(void);
int32_t axon_array_status_v1(void);
uint32_t axon_array_host_ready_v1(const axon_array_v1*);
uint64_t axon_array_generation_v1(const axon_array_v1*);
axon_array_v1 *axon_array_rows_v1(const axon_array_v1*,uint64_t first,uint64_t count);
axon_arrays_v1 *axon_arrays_create_v1(const axon_runtime_v1*, const axon_array_config_v1*);
void axon_arrays_destroy_v1(axon_arrays_v1*);
uintptr_t axon_array_stream_v1(axon_arrays_v1*, int32_t device, uint32_t bulk);
const char *axon_arrays_diagnostics_v1(const axon_arrays_v1*);
axon_array_v1 *axon_array_borrow_v1(axon_arrays_v1*, const axon_array_desc_v1*);
/* empty ignores data and bytes. The shape must be packed. */
axon_array_v1 *axon_array_empty_v1(axon_arrays_v1*, const axon_array_desc_v1*, uint32_t pinned);
axon_array_v1 *axon_array_constant_v1(axon_arrays_v1*, const axon_array_v1*);
int32_t axon_array_describe_v1(const axon_array_v1*, axon_array_desc_v1*);
int32_t axon_array_copy_v1(axon_arrays_v1*, const axon_array_v1 *src, axon_array_v1 *dst);
void axon_array_destroy_v1(axon_array_v1*);
axon_array_plan_v1 *axon_array_prepare_v1(axon_arrays_v1*, const axon_numeric_options_v1*,
    const axon_array_v1 *a, const axon_array_v1 *b, const axon_array_v1 *out, uint32_t bulk);
int32_t axon_array_execute_v1(axon_array_plan_v1*, const axon_array_v1 *a, const axon_array_v1 *b, axon_array_v1 *out);
/* Opt in to comparisons for this host layout. Later prepare calls can
 * refresh the measurement. Execute never changes a plan's device. */
int32_t axon_array_tune_v1(axon_arrays_v1*, const axon_numeric_options_v1*,
    const axon_array_v1 *a, const axon_array_v1 *b, const axon_array_v1 *out,
    uint32_t bulk, int32_t ordinal, uint32_t rounds);
const char *axon_array_diagnostics_v1(const axon_array_plan_v1*);
void axon_array_plan_destroy_v1(axon_array_plan_v1*);

/* The public names share the existing layout and C++ type identity. */
typedef axon_arrays_v1 axon_arrays;
typedef axon_array_v1 axon_array;
typedef axon_array_plan_v1 axon_array_plan;
typedef axon_array_config_v1 axon_array_config;
typedef axon_array_desc_v1 axon_array_desc;

#ifdef __cplusplus
}
#endif
#endif
