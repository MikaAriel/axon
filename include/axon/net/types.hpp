#pragma once

#include "../core.hpp"
#include "../memory.hpp"
#include "policy.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <string>

namespace axon::bulk {

struct Credentials {
    // PEM strings provided by the application. TCP requires mutual TLS.
    std::string ca, certificate, key;
};

// Input is borrowed only for this call. The network handler can run concurrently.
using Handler = std::function<std::uint64_t(context, Bytes)>;

struct Receipt {
    net::route path;
    std::size_t bytes;
    std::uint64_t reply;
};
using Pending = std::future<result<Receipt>>;

// Cumulative sender-side counters. Enable with Config::trace_transfers.
// The times cover all sampled attempts, including dispatch failures. Only
// copies visible to AXON are counted (never copies internal to a transport).
struct TransferStats {
    std::uint64_t dispatched{}, failed{}, queue_ns{}, dispatch_ns{};
    std::uint64_t local{}, inline_uds{}, inline_rpc{}, rdma{}, shm_direct{}, shm_copied{};
    std::uint64_t copy_bytes{}, prepared_shm{}, shm_prepare_ns{};
    // Subsets of shm_prepare_ns, excluding the producer callback.
    std::uint64_t shm_mapping_ns{}, shm_seal_ns{};
};

}  // namespace axon::bulk
