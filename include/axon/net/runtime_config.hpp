#pragma once

#include "features.hpp"

#include "../runtime.hpp"

#include <string>

namespace axon {
#ifdef AXON_HAS_BULK

// Available with Bulk. One standalone YAML document with version: 1 and
// runtime: { ... }. Omitted fields keep their RuntimeOptions defaults.
//   profile: balanced | embedded | latency | throughput
//   optimization: automatic | manual
//   memory_budget: nonnegative decimal bytes
//   pool_policy: auto | required
//   calibration_budget_bytes: nonnegative decimal bytes, 0 skips calibration
//   parallel: {backend: auto | serial | tbb, max_threads: auto | positive integer}
//   shapes: up to 8 mappings. [] uses standard presets.
//     rows, cols: required positive integers
//     col_stride_bytes: positive integer, default 8
//     row_stride_bytes: positive integer, default cols * col_stride_bytes
//     seeded: true | false, default false
//     batch: positive integer, default 1
//   columns, frame_bytes, simultaneous: positive decimal integers
//   workload: frames | thread
//   thread_endpoint: automatic | local | peer (thread only)
//   queue_slots: simultaneous..32 (thread only, defaults to simultaneous)
//   tune_affinity, tune_requests, local_frame_pool: true | false
// Invalid syntax, unknown keys and duplicate keys throw std::invalid_argument.
// Runtime validates dimensions and combinations before calibration.
[[nodiscard]] RuntimeOptions load_runtime_options(const std::string& path);
#endif

}  // namespace axon
