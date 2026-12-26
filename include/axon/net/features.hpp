#pragma once

// CMake exports AXON_HAS_LOCAL and AXON_HAS_BULK on their respective targets.
// Keep the legacy defaults for consumers building directly from the sources.
#if defined(AXON_LOCAL_RUNTIME) && !defined(AXON_HAS_LOCAL)
#define AXON_HAS_LOCAL 1
#endif
#if !defined(AXON_TARGET_FEATURES) && !defined(AXON_NO_BULK) && \
    !defined(AXON_HAS_LOCAL) && !defined(AXON_HAS_BULK)
#define AXON_HAS_BULK 1
#endif
