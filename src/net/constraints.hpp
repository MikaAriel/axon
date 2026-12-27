#pragma once

#include <axon/net/config.hpp>

#include <stdexcept>

namespace axon::bulk::detail {
inline constexpr std::size_t max_pending = 32;
inline constexpr std::size_t max_channels = 8;
inline constexpr std::size_t pending_bytes = 64U * 1024 * 1024;

// Shared by the lightweight, in-process worker and by the full transport.
inline void check_storage(const Config& c) {
    if (!c.rdma_pool.empty()) {
        if (c.transport != Transport::grpc || !c.rdma_port)
            throw std::invalid_argument("rdma_pool requires an explicit RDMA endpoint");
        memory::validate_pool(c.rdma_pool);
        for (auto spec : c.rdma_pool)
            if (spec.initial != spec.limit)
                throw std::invalid_argument("rdma_pool requires fixed size classes");
        if (c.rdma_pool.back().bytes < c.max_bytes)
            throw std::invalid_argument("rdma_pool must cover max_bytes");
    }
    if ((c.rpc_channels || c.max_inflight_bytes) && c.transport != Transport::grpc)
        throw std::invalid_argument("channel settings require a network gRPC Peer");
    if (c.rpc_channels && (!*c.rpc_channels || *c.rpc_channels > max_channels ||
                           *c.rpc_channels > c.queue_slots.value_or(max_pending)))
        throw std::invalid_argument("rpc_channels must fit the queue and be in 1..8");
    if (c.max_inflight_bytes && (!*c.max_inflight_bytes || *c.max_inflight_bytes > pending_bytes))
        throw std::invalid_argument("max_inflight_bytes must be in 1..67108864");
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
