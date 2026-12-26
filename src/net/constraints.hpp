#pragma once

#include <axon/net/config.hpp>

#include <stdexcept>

namespace axon::bulk::detail {
inline constexpr std::size_t max_pending = 32;
inline constexpr std::size_t pending_bytes = 64U * 1024 * 1024;

// Shared by the lightweight, in-process worker and by the full transport.
inline void check_storage(const Config& c) {
    if (c.peer_cpu && *c.peer_cpu < 0) throw std::invalid_argument("peer_cpu must be nonnegative");
    if (c.queue_slots && (!*c.queue_slots || *c.queue_slots > max_pending))
        throw std::invalid_argument("queue_slots outside 1..32");
    if (c.request_slots > 65536) throw std::invalid_argument("too many request slots");
    if (c.local_frame_pool && c.frame_pool.empty())
        throw std::invalid_argument("local_frame_pool requires frame_pool");
    if (!c.frame_pool.empty()) memory::validate_pool(c.frame_pool);
    if (!c.timeout_ms || c.timeout_ms > 60000) throw std::invalid_argument("timeout_ms outside 1..60000");
    if (!c.max_bytes || c.max_bytes > 32U * 1024 * 1024) throw std::invalid_argument("invalid max_bytes");
    if (!c.inline_bytes || c.inline_bytes > c.max_bytes) throw std::invalid_argument("invalid inline_bytes");
    if (c.crossover_bytes && (!*c.crossover_bytes || *c.crossover_bytes > c.max_bytes))
        throw std::invalid_argument("invalid crossover_bytes");
    if (c.shm_budget && c.transport != Transport::grpc_uds)
        throw std::invalid_argument("shm_budget requires grpc_uds");
}
inline void check_thread(const Config& c) {
    if (c.transport != Transport::thread || c.target.empty() || c.discovery ||
        c.target.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
            != std::string::npos || !c.rdma_ipv4.empty() || c.rdma_port ||
        (c.mode != net::bulk_mode::automatic && c.mode != net::bulk_mode::inline_only))
        throw std::invalid_argument("invalid thread endpoint");
}
} // namespace axon::bulk::detail
