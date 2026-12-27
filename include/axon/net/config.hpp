#pragma once

#include "../memory/pool.hpp"
#include "../task/realtime.hpp"
#include "discovery.hpp"
#include "features.hpp"
#include "policy.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <memory>
#include <string>
#include <vector>

namespace axon::memory { class MemoryBudget; }

namespace axon::bulk {

enum class Transport { thread, grpc_uds, grpc };

struct Config {
    Transport transport = Transport::thread;
    std::string target{};
    net::bulk_mode mode = net::bulk_mode::automatic;
    std::optional<std::size_t> crossover_bytes{};
    std::size_t max_bytes = 32U * 1024 * 1024;
    std::size_t inline_bytes = max_bytes;
    std::uint32_t timeout_ms = 5000;
    std::string rdma_ipv4{};
    std::uint16_t rdma_port = 0;
    // A server advertises its target. A peer browses only without a fixed target.
    std::optional<axon::discovery::Service> discovery{};
    // Logical CPU for the Peer's dispatch thread. Omission inherits the creator's mask.
    std::optional<int> peer_cpu{};
    // Per-Peer storage for non-shared frames. Empty keeps ordinary heap allocation.
    std::vector<memory::SizeClass> frame_pool{};
    // Bind acquisition to the Peer constructor thread. Release is unrestricted.
    bool local_frame_pool = false;
    // A Peer preallocates its inbox. Previously fixed at 32 messages.
    std::optional<std::size_t> queue_slots{};
    // Optional fixed pool of completion states. Holding a future retains a slot.
    std::size_t request_slots = 0;
    // Programmatic budgets may be shared by several owners. Frame mappings
    // use a separate allowance because they can also be shared across processes.
    std::shared_ptr<memory::MemoryBudget> managed_budget{};
    std::shared_ptr<memory::MemoryBudget> shm_budget{};
    bool trace_transfers = false;
    // LocalPeer only. SPSC submissions must come from the creating thread.
    std::optional<task::RealtimeOptions> realtime{};
    // Keep a runtime-assigned CPU reserved while the endpoint is alive.
    std::shared_ptr<void> cpu_lease{};
    // gRPC Peer only. Omission preserves one ordered connection. Opting into
    // multiple channels permits independent requests to complete out of order.
    std::optional<std::size_t> rpc_channels{};
    // Total accepted payload, including active calls, across all channels.
    // Parallel peers default to 64 MiB. Serial peers retain the old queue limit.
    std::optional<std::size_t> max_inflight_bytes{};
    // Server only. Fixed receive storage for the trusted rsockets side channel.
    std::vector<memory::SizeClass> rdma_pool{};
};

// Validation throws std::invalid_argument for invalid settings. LocalPeer
// accepts only thread endpoints, even in a build that also includes Bulk.
#ifdef AXON_HAS_LOCAL
namespace local { void validate(const Config&); }
#endif
#ifdef AXON_HAS_BULK
void validate(const Config&);
[[nodiscard]] Config load_config(const std::string& path, const std::string& connection);
#elif defined(AXON_HAS_LOCAL)
using local::validate;
#endif

}  // namespace axon::bulk
