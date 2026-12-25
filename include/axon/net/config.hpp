#pragma once

#include "discovery.hpp"
#include "policy.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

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
};

// Both functions throw std::invalid_argument for invalid settings.
void validate(const Config&);
[[nodiscard]] Config load_config(const std::string& path, const std::string& connection);

}  // namespace axon::bulk
