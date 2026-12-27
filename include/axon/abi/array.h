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
typedef struct axon_array_graph_v1 axon_array_graph_v1;
typedef struct axon_array_config_v1 {
    uint32_t struct_size, abi_version;
    int32_t device; /* -2 auto, -1 CPU, >=0 CUDA ordinal */
    uint32_t copy_never, latency_sms;
    uint64_t pinned_bytes, device_bytes, chunk_bytes; /* UINT64_MAX for unlimited */
} axon_array_config_v1;
enum {
    AXON_ARRAY_GRAPH_STAGED = 0, AXON_ARRAY_GRAPH_CHAINED = 1, AXON_ARRAY_GRAPH_REPLAY = 2
};
/* The original context factory and config remain unchanged. Poll counts of
 * -1 inherit the build setting. A zero chunk size requires chunks_per_wait=1. */
typedef struct axon_array_config_ex_v1 {
    uint32_t struct_size, abi_version;
    axon_array_config_v1 base;
    int32_t latency_polls, bulk_polls;
    uint32_t chunks_per_wait, mapped_io, graph_mode;
} axon_array_config_ex_v1;
/* Values are numbered inputs first, then nodes in declaration order.
 * Each operand must refer to an earlier value. Unary nodes use UINT64_MAX for b. */
typedef struct axon_array_graph_node_v1 {
    axon_numeric_options_v1 options;
    uint64_t a, b;
} axon_array_graph_node_v1;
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
axon_arrays_v1 *axon_arrays_create_ex_v1(const axon_runtime_v1*, const axon_array_config_ex_v1*);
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
/* Measure a missing or stale host layout once, then bind that exact decision.
 * Each context owns one CUDA device. Use a distinct context for another ordinal. */
axon_array_plan_v1 *axon_array_prepare_tuned_v1(axon_arrays_v1*, const axon_numeric_options_v1*,
    const axon_array_v1 *a, const axon_array_v1 *b, const axon_array_v1 *out,
    uint32_t bulk, int32_t ordinal, uint32_t rounds, uint32_t force);
int32_t axon_array_execute_v1(axon_array_plan_v1*, const axon_array_v1 *a, const axon_array_v1 *b, axon_array_v1 *out);
/* Opt in to comparisons for this host layout. Later prepare calls can
 * refresh the measurement. Execute never changes a plan's device. */
int32_t axon_array_tune_v1(axon_arrays_v1*, const axon_numeric_options_v1*,
    const axon_array_v1 *a, const axon_array_v1 *b, const axon_array_v1 *out,
    uint32_t bulk, int32_t ordinal, uint32_t rounds);
const char *axon_array_diagnostics_v1(const axon_array_plan_v1*);
void axon_array_plan_destroy_v1(axon_array_plan_v1*);

/* One execution slot. The graph borrows examples only during preparation.
 * Execute is synchronous and accepts new buffers with matching layouts.
 * Join callers before destruction. The diagnostics string is thread-local
 * and remains valid until the next array diagnostics call on this thread. */
axon_array_graph_v1 *axon_array_graph_prepare_v1(axon_arrays_v1*,
    const axon_array_graph_node_v1 *nodes, uint64_t node_count,
    const axon_array_v1 *const *inputs, uint64_t input_count, const axon_array_v1 *out, uint32_t bulk);
int32_t axon_array_graph_execute_v1(axon_array_graph_v1*,
    const axon_array_v1 *const *inputs, uint64_t input_count, axon_array_v1 *out);
const char *axon_array_graph_diagnostics_v1(const axon_array_graph_v1*);
void axon_array_graph_destroy_v1(axon_array_graph_v1*);

/* The public names share the existing layout and C++ type identity. */
typedef axon_arrays_v1 axon_arrays;
typedef axon_array_v1 axon_array;
typedef axon_array_plan_v1 axon_array_plan;
typedef axon_array_config_v1 axon_array_config;
typedef axon_array_config_ex_v1 axon_array_config_ex;
typedef axon_array_graph_node_v1 axon_array_graph_node;
typedef axon_array_graph_v1 axon_array_graph;
typedef axon_array_desc_v1 axon_array_desc;

#ifdef __cplusplus
}
#endif
#endif
