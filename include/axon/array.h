#ifndef AXON_ARRAY_H
#define AXON_ARRAY_H
#include "numeric.h"
#include "abi/array.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Automatic device selection, no explicit memory limit. */
#define AXON_ARRAY_CONFIG_INIT { sizeof(axon_array_config), 1, -2, 0, 0, UINT64_MAX, UINT64_MAX, 0 }

/* Pointer factories return NULL on error. Retrieve detail immediately on this thread. */
const char *axon_array_error(void);
int32_t axon_array_status(void);
uint32_t axon_array_host_ready(const axon_array*);
uint64_t axon_array_generation(const axon_array*);
axon_array *axon_array_rows(const axon_array*,uint64_t first,uint64_t count);
axon_arrays *axon_arrays_create(const axon_runtime*, const axon_array_config*);
void axon_arrays_destroy(axon_arrays*);
uintptr_t axon_array_stream(axon_arrays*, int32_t device, uint32_t bulk);
const char *axon_arrays_diagnostics(const axon_arrays*);
axon_array *axon_array_borrow(axon_arrays*, const axon_array_desc*);
/* empty ignores data and bytes. The shape must be packed. */
axon_array *axon_array_empty(axon_arrays*, const axon_array_desc*, uint32_t pinned);
axon_array *axon_array_constant(axon_arrays*, const axon_array*);
int32_t axon_array_describe(const axon_array*, axon_array_desc*);
int32_t axon_array_copy(axon_arrays*, const axon_array *src, axon_array *dst);
void axon_array_destroy(axon_array*);
axon_array_plan *axon_array_prepare(axon_arrays*, const axon_numeric_options*,
    const axon_array *a, const axon_array *b, const axon_array *out, uint32_t bulk);
int32_t axon_array_execute(axon_array_plan*, const axon_array *a, const axon_array *b, axon_array *out);
/* Opt in to comparisons for this host layout. Later prepare calls can
 * refresh the measurement. Execute never changes a plan's device. */
int32_t axon_array_tune(axon_arrays*, const axon_numeric_options*,
    const axon_array *a, const axon_array *b, const axon_array *out,
    uint32_t bulk, int32_t ordinal, uint32_t rounds);
const char *axon_array_diagnostics(const axon_array_plan*);
void axon_array_plan_destroy(axon_array_plan*);

#ifdef __cplusplus
}
#endif
#endif
