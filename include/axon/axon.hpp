#pragma once

#include "core.hpp"
#include "counters.hpp"
#include "math.hpp"
#include "memory.hpp"
#include "net/features.hpp"
#include "runtime.hpp"
#include "device.hpp"
#include "runtime_policy.hpp"
#include "array.hpp"
#include "task.hpp"
#include "task/isolation.hpp"
#include "task/slot_worker.hpp"
#include "task/graph.hpp"

#ifdef AXON_HAS_INFERENCE
#include "inference_session.hpp"
#include "inference_replicas.hpp"
#endif
#ifdef AXON_HAS_TENSORRT
#include "inference_tensorrt.hpp"
#endif

#ifdef AXON_HAS_LOCAL
#include "net/local.hpp"
#include "task/numeric_worker.hpp"
#endif
#ifdef AXON_HAS_SHM_SLOTS
#include "net/slot_hub.hpp"
#endif
#if defined(AXON_HAS_LOCAL) || defined(AXON_HAS_BULK)
#include "task/pipeline.hpp"
#endif

#if defined(AXON_HAS_DB) || defined(AXON_WITH_POSTGRESQL)
#include "db.hpp"
#include "db/array.hpp"
#include "db/profile.hpp"
#include "db/worker.hpp"
#include "db/reader.hpp"
#include "db/receipt.hpp"
#include "db/path_profile.hpp"
#include "db/trace.hpp"
#include "db/window.hpp"
#ifdef AXON_WITH_POSTGRESQL
#include "db/pg_copy.hpp"
#endif
#endif
#ifdef AXON_HAS_DB_INFERENCE
#include "db/inference.hpp"
#include "db/automatic.hpp"
#endif

#ifdef AXON_HAS_BULK
#include "net.hpp"
#include "net/runtime_config.hpp"
#endif
