#ifndef AXON_ABI_MEMORY_H
#define AXON_ABI_MEMORY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#define AXON_MEMORY_NOEXCEPT noexcept
#else
#define AXON_MEMORY_NOEXCEPT
#endif

/* Copy prefix followed by nonempty data into a sealed Linux memfd. Sizes
 * are in bytes. A zero-length prefix is ignored. Keep each nonempty range
 * readable and unchanged until return. On success the caller must close the
 * returned CLOEXEC descriptor (>= 3). On failure returns a negative errno. */
int axon_memory_seal_v1(const void *prefix, size_t prefix_size,
                        const void *data, size_t data_size) AXON_MEMORY_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#undef AXON_MEMORY_NOEXCEPT
#endif
