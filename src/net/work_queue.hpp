#pragma once

#include "constraints.hpp"
#include "request_pool.hpp"
#include "../reservation.hpp"

#include <axon/memory/budget.hpp>
#include <axon/task/channel.hpp>

#include <atomic>
#include <chrono>
#include <optional>

namespace axon::bulk::detail {
using net::route;
inline std::unexpected<failure> reject(status why, delivery state = delivery::not_sent) {
    return std::unexpected(failure{why, state});
}
inline std::optional<status> interrupted(const context& ctx) {
    if (ctx.stop.stop_requested()) return status::cancelled;
    if (clock::now() >= ctx.deadline) return status::expired;
    return {};
}
inline result<Receipt> dispatch_local(const Handler& handle, context ctx, Bytes bytes) {
    if (auto error = interrupted(ctx)) return reject(*error);
    try {
        auto reply = handle(ctx, bytes);
        if (auto error = interrupted(ctx)) return reject(*error, delivery::replied);
        return Receipt{route::view, bytes.size(), reply};
    } catch (...) {
        return reject(interrupted(ctx).value_or(status::internal), delivery::uncertain);
    }
}

struct TransferTrace {
    using Counter = std::atomic<std::uint64_t>;
    Counter dispatched{}, failed{}, queue_ns{}, dispatch_ns{};
    Counter local{}, inline_uds{}, inline_rpc{}, rdma{}, shm_direct{}, shm_copied{};
    Counter copy_bytes{}, prepared_shm{}, shm_prepare_ns{}, shm_mapping_ns{}, shm_seal_ns{};
    static auto elapsed(clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - start).count();
    }
    TransferStats snapshot() const noexcept {
        return {dispatched, failed, queue_ns, dispatch_ns, local, inline_uds, inline_rpc, rdma,
                shm_direct, shm_copied, copy_bytes, prepared_shm, shm_prepare_ns,
                shm_mapping_ns, shm_seal_ns};
    }
};

// The endpoint pins a negotiated Link at acceptance. Local-only workers
// instantiate the queue with Link=void and never link protobuf or gRPC.
template<class Link>
struct WorkQueue {
    struct Work {
        context ctx;
        Frame frame;
        route path;
        std::optional<Completion> completion;
        std::shared_ptr<const Link> link;
        clock::time_point submitted;
    };
    using Inbox = task::channel<Work>;
    static std::size_t bytes(std::size_t slots) {
        if (slots > max_pending) throw std::invalid_argument("invalid queue capacity");
        return (slots ? slots : max_pending) * Inbox::slot_bytes;
    }
    static Inbox make_inbox(std::size_t slots) try {
        return Inbox(slots, pending_bytes);
    } catch (const std::bad_alloc&) {
        throw memory::detail::ReservationFailure("queue", bytes(slots));
    }

    const bool tracing;
    memory::Reservation reservation;
    Inbox inbox;
    std::optional<memory::Pool> pool;
    std::optional<memory::Pool> requests;
    std::atomic<std::size_t> failures{0};
    TransferTrace trace;

    explicit WorkQueue(const Config& cfg)
        : tracing(cfg.trace_transfers),
          reservation(cfg.managed_budget
              ? cfg.managed_budget->reserve(bytes(cfg.queue_slots.value_or(max_pending)))
              : memory::Reservation{}),
          inbox(make_inbox(cfg.queue_slots.value_or(max_pending))) {
        if (!cfg.frame_pool.empty())
            pool.emplace(memory::detail::reserve_pool("frame pool", cfg.frame_pool,
                                                       cfg.local_frame_pool, cfg.managed_budget));
        if (const auto n = cfg.request_slots) {
            const memory::SizeClass spec{request_bytes, n, n};
            requests.emplace(memory::detail::reserve_pool("request pool", {&spec, 1}, false,
                                                           cfg.managed_budget));
        }
    }
    // Build non-pooled future state before taking the endpoint lock. A
    // shared future keeps its allocator and charge even after peer shutdown.
    bool prepare_completion(std::optional<Completion>& completion, const Config& cfg) const {
        if (requests) return true;
        if (!cfg.managed_budget) completion.emplace();
        else {
            try {
                completion.emplace(std::allocator_arg,
                                   memory::BudgetAllocator<std::byte>{cfg.managed_budget});
            } catch (const std::bad_alloc&) { return false; }
        }
        return true;
    }
    // Called under the negotiated endpoint lock. On failure preserve the caller's handle.
    result<void> post(context ctx, Frame&& frame, route selected, Pending* pending,
                      std::shared_ptr<const Link> link, std::optional<Completion> completion) {
        if (pending) {
            if (requests) {
                auto acquired = acquire_completion(*requests);
                if (!acquired) return reject(acquired.error());
                completion.emplace(std::move(*acquired));
            }
            *pending = completion->get_future();
        }
        const auto size = frame.bytes().size();
        Work work{ctx, std::move(frame), selected, std::move(completion), std::move(link),
                  tracing ? clock::now() : clock::time_point{}};
        if (auto sent = inbox.try_send(std::move(work), size); !sent) {
            if (pending) *pending = {};
            frame = std::move(work.frame);
            return reject(sent.error());
        }
        return {};
    }

    template<class Invoke, class OnFailure>
    void run(Invoke dispatch, OnFailure failure_hook) {
        for (;;) {
            auto next = inbox.receive({clock::now() + std::chrono::hours(1)});
            if (!next) {
                if (next.error() == status::closed) return;
                continue;
            }
            const auto start = tracing ? clock::now() : clock::time_point{};
            auto result = dispatch(*next);
            if (tracing) {
                trace.queue_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                    start - next->submitted).count();
                trace.dispatch_ns += TransferTrace::elapsed(start);
                ++trace.dispatched;
                if (!result) ++trace.failed;
                if (next->path == route::view) ++trace.local;
            }
            // A waiter may immediately need the same block for its next request.
            next->frame = {};
            if (!result) failure_hook(*next, result.error());
            if (next->completion) next->completion->set_value(std::move(result));
            else if (!result) ++failures;
        }
    }
};
} // namespace axon::bulk::detail
