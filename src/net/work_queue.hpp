#pragma once

#include "constraints.hpp"
#include "request_pool.hpp"
#include "spsc_inbox.hpp"
#include "../reservation.hpp"

#include <axon/memory/budget.hpp>
#include <axon/task/channel.hpp>
#include <axon/task/in_flight.hpp>

#include <atomic>
#include <chrono>
#include <optional>
#include <variant>
#include <vector>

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
template<class F>
inline result<Receipt> dispatch_local(const F& handle, context ctx, Bytes bytes) {
    if (auto error = interrupted(ctx)) return reject(*error);
    try {
        result<std::uint64_t> reply = handle(ctx, bytes);
        if (!reply) return std::unexpected(reply.error());
        if (auto error = interrupted(ctx)) return reject(*error, delivery::replied);
        return Receipt{route::view, bytes.size(), *reply};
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

struct RealtimeTrace {
    using Counter = std::atomic<std::uint64_t>;
    Counter submitted{}, completed{}, busy{}, wrong_producer{};
    Counter expired{}, cancelled{}, late_replies{}, max_queue_ns{}, max_dispatch_ns{};
    Counter queue_full{}, request_exhausted{};

    void record(status why, delivery sent = delivery::not_sent) noexcept {
        if (why == status::busy) ++busy;
        if (why == status::cancelled) ++cancelled;
        if (why == status::expired) {
            ++expired;
            if (sent == delivery::replied) ++late_replies;
        }
    }
    // Only the worker updates the time maxima.
    void finish(std::uint64_t queue_ns, std::uint64_t dispatch_ns) noexcept {
        if (queue_ns > max_queue_ns.load(std::memory_order_relaxed)) max_queue_ns = queue_ns;
        if (dispatch_ns > max_dispatch_ns.load(std::memory_order_relaxed)) max_dispatch_ns = dispatch_ns;
        ++completed;
    }
    task::RealtimeStats snapshot(const Config& cfg) const noexcept {
        if (!cfg.realtime) return {};
        const auto done = completed.load();
        return {true, cfg.peer_cpu.value_or(-1), *cfg.realtime, submitted, done, busy,
                wrong_producer, expired, cancelled, late_replies, max_queue_ns, max_dispatch_ns,
                queue_full, request_exhausted};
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
        task::detail::InFlight in_flight;
    };
    using Channel = task::channel<Work>;
    using Ring = SpscInbox<Work>;
    using Inbox = std::variant<Channel, Ring>;
    static_assert(Channel::slot_bytes == Ring::slot_bytes);
    static std::size_t bytes(std::size_t slots) {
        if (slots > max_pending) throw std::invalid_argument("invalid queue capacity");
        return (slots ? slots : max_pending) * Channel::slot_bytes;
    }
    static Inbox make_inbox(std::size_t slots, const std::optional<task::RealtimeOptions>& rt) try {
        if (rt && rt->spsc) return Inbox(std::in_place_type<Ring>, slots, pending_bytes, rt->lock_queue);
        return Inbox(std::in_place_type<Channel>, slots, pending_bytes);
    } catch (const std::bad_alloc&) {
        throw memory::detail::ReservationFailure("queue", bytes(slots));
    }

    const bool tracing;
    const bool realtime;
    memory::Reservation reservation;
    Inbox inbox;
    // Extra consumers have disjoint FIFO slots, but use the same reservation,
    // request pool and frame pool. The local SPSC path never uses these.
    std::vector<std::unique_ptr<Channel>> extra;
    const std::size_t payload_limit;
    std::atomic<std::size_t> accepted_bytes{};
    std::optional<memory::Pool> pool;
    std::optional<memory::Pool> requests;
    std::atomic<std::size_t> failures{0};
    TransferTrace trace;
    RealtimeTrace rt;

    static std::size_t lane_slots(const Config& cfg, std::size_t lane) {
        const auto slots = cfg.queue_slots.value_or(max_pending);
        const auto lanes = cfg.rpc_channels.value_or(1);
        return slots / lanes + (lane < slots % lanes);
    }
    explicit WorkQueue(const Config& cfg)
        : tracing(cfg.trace_transfers), realtime(cfg.realtime.has_value()),
          reservation(cfg.managed_budget
              ? cfg.managed_budget->reserve(bytes(cfg.queue_slots.value_or(max_pending)))
              : memory::Reservation{}),
          inbox(make_inbox(lane_slots(cfg, 0), cfg.realtime)),
          payload_limit(cfg.max_inflight_bytes.value_or(cfg.rpc_channels.value_or(1) > 1 ? pending_bytes : 0)) {
        for (std::size_t i = 1; i < cfg.rpc_channels.value_or(1); ++i)
            extra.push_back(std::make_unique<Channel>(lane_slots(cfg, i), pending_bytes));
        if (!cfg.frame_pool.empty())
            pool.emplace(memory::detail::reserve_pool("frame pool", cfg.frame_pool,
                                                       cfg.local_frame_pool, cfg.managed_budget));
        if (const auto n = cfg.request_slots) {
            const memory::SizeClass spec{request_bytes, n, n};
            requests.emplace(memory::detail::reserve_pool("request pool", {&spec, 1}, false,
                                                           cfg.managed_budget));
        }
        if (cfg.realtime && cfg.realtime->lock_pools) {
            pool->lock_pages();
            requests->lock_pages();
        }
    }
    bool on_producer() const noexcept {
        const auto* ring = std::get_if<Ring>(&inbox);
        return !ring || ring->on_producer();
    }
    void close() {
        std::visit([](auto& q) { q.close(); }, inbox);
        for (auto& q : extra) q->close();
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
                      std::shared_ptr<const Link> link, std::optional<Completion> completion,
                      task::detail::InFlight in_flight, std::size_t lane = 0, bool independent = false) {
        const auto size = frame.bytes().size();
        // Only gRPC uses this charge. Its producers are serialized by Peer.
        if (payload_limit) {
            if (size > payload_limit) return reject(status::invalid);
            if (size > payload_limit - accepted_bytes.load()) return reject(status::busy);
        }
        if (pending) {
            if (requests) {
                auto acquired = acquire_completion(*requests);
                if (!acquired) {
                    if (realtime && acquired.error() == status::busy) ++rt.request_exhausted;
                    return reject(acquired.error());
                }
                completion.emplace(std::move(*acquired));
            }
            *pending = completion->get_future();
        }
        if (realtime) {
            if (auto why = interrupted(ctx)) {
                if (pending) *pending = {};
                return reject(*why);
            }
        }
        Work work{ctx, std::move(frame), selected, std::move(completion), std::move(link),
                  tracing || realtime ? clock::now() : clock::time_point{}, std::move(in_flight)};
        // Publish the count first so an immediately completing worker cannot
        // appear to finish more work than was submitted.
        if (realtime) ++rt.submitted;
        if (payload_limit) accepted_bytes += size;
        auto send = [&](auto& q) { return q.try_send(std::move(work), size); };
        auto try_lane = [&](std::size_t i) { return i ? send(*extra[i - 1]) : std::visit(send, inbox); };
        auto sent = try_lane(lane);
        // A full keyed lane should not block independent traffic. try_send
        // leaves Work intact on rejection. Never resubmit a published call.
        if (independent) {
            for (std::size_t i = 1; !sent && sent.error() == status::busy && i <= extra.size(); ++i)
                sent = try_lane((lane + i) % (extra.size() + 1));
        }
        if (!sent) {
            if (payload_limit) accepted_bytes -= size;
            if (realtime) {
                --rt.submitted;
                if (sent.error() == status::busy) ++rt.queue_full;
            }
            if (pending) *pending = {};
            frame = std::move(work.frame);
            return reject(sent.error());
        }
        return {};
    }

    template<class Invoke, class OnFailure>
    void run(Invoke dispatch, OnFailure failure_hook, std::size_t lane = 0) {
        auto* ring = std::get_if<Ring>(&inbox);
        auto* channel = lane ? extra[lane - 1].get() : std::get_if<Channel>(&inbox);
        for (;;) {
            auto next = ring ? ring->receive() : channel->receive(
                {clock::now() + std::chrono::hours(1)});
            if (!next) {
                if (next.error() == status::closed) return;
                continue;
            }
            const auto start = tracing || realtime ? clock::now() : clock::time_point{};
            auto result = dispatch(*next);
            if (tracing || realtime) {
                const auto queue_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    start - next->submitted).count();
                const auto dispatch_ns = TransferTrace::elapsed(start);
                if (tracing) {
                    trace.queue_ns += queue_ns;
                    trace.dispatch_ns += dispatch_ns;
                    ++trace.dispatched;
                    if (!result) ++trace.failed;
                    if (next->path == route::view) ++trace.local;
                }
                if (realtime) {
                    if (!result) rt.record(result.error().reason, result.error().sent);
                    rt.finish(queue_ns, dispatch_ns);
                }
            }
            // A waiter may immediately need the same block for its next request.
            const auto released = payload_limit ? next->frame.bytes().size() : 0;
            next->frame = {};
            if (released) accepted_bytes -= released;
            if (!result) failure_hook(*next, result.error());
            next->in_flight.release();
            if (next->completion) next->completion->set_value(std::move(result));
            else if (!result) ++failures;
        }
    }
};
} // namespace axon::bulk::detail
