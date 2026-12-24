#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <stop_token>

namespace axon {
using clock = std::chrono::steady_clock;
struct context {
    clock::time_point deadline;
    std::stop_token stop{};
};

enum class status { invalid, busy, expired, cancelled, unavailable, denied, closed, internal };
enum class delivery { not_sent, uncertain, replied };
struct failure {
    status reason;
    delivery sent;
};
template<class T> using result = std::expected<T, failure>;

namespace net {
enum class semantics { once, read_only };
struct policy {
    semantics operation = semantics::once;
    unsigned max_attempts = 1;  // includes the first attempt
};
enum class decision { finish, retry_read, reconcile };

// For completed unary attempts only. "reconcile" reports uncertainty to the
// owner. It never issues a request, including after cancellation or timeout.
constexpr decision on_failure(policy rule, failure error, unsigned attempts,
                              bool cancelled, clock::duration remaining,
                              clock::duration retry_cost) noexcept {
    if (rule.operation == semantics::once && error.sent == delivery::uncertain)
        return decision::reconcile;
    if (rule.operation == semantics::read_only && error.reason == status::unavailable &&
        attempts > 0 && attempts < rule.max_attempts && !cancelled &&
        retry_cost > clock::duration::zero() && remaining > retry_cost)
        return decision::retry_read;
    return decision::finish;
}

enum class endpoint { in_process, private_uds, remote };
enum class route { view, shared, inline_uds, inline_rpc, reject, rdma };
enum class sharing { unavailable, leased, invalid };
struct transport {
    endpoint peer;
    bool authorized;       // covers the actual peer and requested operation
    sharing local_buffer;  // unavailable capability vs. rejected descriptor
    bool inline_allowed;   // full envelope fits, protocol allows inline
};

// Select once, before dispatch. A stale or invalid descriptor fails closed.
constexpr route select(transport t) noexcept {
    if (!t.authorized || t.local_buffer == sharing::invalid) return route::reject;
    switch (t.peer) {
        case endpoint::in_process: return route::view;
        case endpoint::private_uds:
            if (t.local_buffer == sharing::leased) return route::shared;
            return t.inline_allowed ? route::inline_uds : route::reject;
        case endpoint::remote: return t.inline_allowed ? route::inline_rpc : route::reject;
    }
    return route::reject;
}

// Optional bulk policy for an authenticated, negotiated method and peer.
// A missing crossover means that auto has no evidence for this optimization.
enum class bulk_mode { automatic, inline_only, require_shm, require_rdma };
struct bulk_policy {
    bulk_mode mode;
    std::optional<std::size_t> crossover_bytes;
    std::size_t method_limit;
};
struct bulk_message {
    std::size_t bytes;
    sharing rdma_slot;  // leased only after link, permissions and both buffers are ready
    bool dispatch_started;
};

constexpr route select_bulk(transport t, bulk_policy p, bulk_message m) noexcept {
    if (!t.authorized || m.dispatch_started || m.bytes > p.method_limit ||
        t.local_buffer == sharing::invalid || m.rdma_slot == sharing::invalid)
        return route::reject;
    const bool shm = t.peer == endpoint::private_uds && t.local_buffer == sharing::leased;
    const bool rdma = t.peer == endpoint::remote && m.rdma_slot == sharing::leased;
    switch (p.mode) {
        case bulk_mode::require_shm: return shm ? route::shared : route::reject;
        case bulk_mode::require_rdma: return rdma ? route::rdma : route::reject;
        case bulk_mode::automatic:
            if (p.crossover_bytes && m.bytes >= *p.crossover_bytes) {
                if (shm) return route::shared;
                if (rdma) return route::rdma;
            }
            break;
        case bulk_mode::inline_only: break;
        default: return route::reject;
    }
    // Keep in-process views. For IPC/RPC the full envelope must fit.
    return select({t.peer, t.authorized, sharing::unavailable, t.inline_allowed});
}
}  // namespace net
}  // namespace axon
