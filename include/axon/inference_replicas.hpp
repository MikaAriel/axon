#pragma once

#include "inference_rt.hpp"
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace axon::inference {

struct ReplicaTicket {
    std::size_t replica;
    task::SlotTicket slot;
    bool operator==(const ReplicaTicket&) const = default;
};

struct ReplicaCompletion {
    ReplicaTicket ticket;
    DeadlineCompletion completion;
};

// Explicit concurrency for one AXIR image. Use a single producer for all
// methods and construct outside a deadline. Each worker has its own engine,
// weights, arena, stream (on CUDA), queue and result leases. Options ceilings
// and queue depth apply per worker. ResourcePool and slot_bytes are aggregate.
// The caller keeps the AXIR bytes immutable through construction only.
//
// Results are FIFO within a replica and may be reordered across replicas.
// Collect every accepted ticket even after cancellation or close. No automatic
// routing from Session, replay, periodic qualification or hard time guarantee.
class ReplicaService {
    struct Stamp { clock::time_point offered, deadline; };
    std::unique_ptr<task::detail::SlotPages<Stamp>> stamps_;
    std::vector<std::unique_ptr<DeadlineService>> workers_;
    const std::size_t slots_;
    std::uint64_t producer_{};
    bool consuming_{};
    std::size_t submit_{}, take_{}, bytes_{};
    Shape input_{}, output_{};

    bool producer() const noexcept {
        return producer_==task::detail::slot_producer && !consuming_;
    }
    auto& stamp(std::size_t lane, task::SlotTicket ticket) noexcept {
        return (*stamps_)[static_cast<std::uint32_t>(lane*slots_+ticket.index)];
    }
    static auto reject(status reason) noexcept {
        return std::unexpected(failure{reason,delivery::not_sent});
    }
    std::size_t next(std::size_t lane) const noexcept {
        return lane+1==workers_.size() ? 0 : lane+1;
    }

public:
    ReplicaService(std::span<const std::byte> axir, std::size_t replicas, Options engine,
                   DeadlineOptions worker={})
        : slots_(worker.slots.slots) {
        if (!replicas || !slots_ || replicas>(SEM_VALUE_MAX-1u)/slots_)
            throw std::invalid_argument("invalid inference replica capacity");
        if (!engine.pool || engine.replay || engine.background || engine.lanes || engine.duplex ||
            engine.latency_sms || engine.tune || worker.slots.realtime.scheduler!=task::Scheduler::normal)
            throw std::invalid_argument("replicas need a shared pool and a fixed, non-replay foreground route");
        const auto page=::sysconf(_SC_PAGESIZE);
        if (page<=0) throw std::runtime_error("unknown page size");
        if (replicas*slots_>(worker.slot_bytes-worker.slot_bytes%page)/sizeof(Stamp)) throw std::bad_alloc{};
        if (!worker.slots.budget)
            worker.slots.budget=std::make_shared<memory::MemoryBudget>(worker.slot_bytes);
        stamps_=std::make_unique<task::detail::SlotPages<Stamp>>(
            replicas*slots_,worker.slots.budget,worker.slots.realtime.lock_queue);
        bytes_=stamps_->bytes();
        if (bytes_>worker.slot_bytes) throw std::bad_alloc{};
        worker.slot_bytes-=bytes_;
        for (std::size_t i=0; i<replicas; ++i) {
            auto local=Engine::from_bytes(axir,engine);
            if (!i) {
                input_=local.input();
                output_=local.output();
            }
            auto lane=std::make_unique<DeadlineService>(std::move(local),worker);
            const auto size=lane->reserved_bytes();
            if (size>worker.slot_bytes) throw std::bad_alloc{};
            bytes_+=size;
            worker.slot_bytes-=size;
            workers_.push_back(std::move(lane));
        }
        producer_=task::detail::slot_producer;
    }
    ReplicaService(const ReplicaService&)=delete;
    ReplicaService& operator=(const ReplicaService&)=delete;
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t replicas() const noexcept { return workers_.size(); }
    [[nodiscard]] Shape input() const noexcept { return input_; }
    [[nodiscard]] Shape output() const noexcept { return output_; }

    [[nodiscard]] result<ReplicaTicket> try_submit(const context& ctx,std::span<const float> x) noexcept {
        return try_submit_at(clock::now(),ctx,x);
    }
    // Include producer lateness in elapsed_ns. The context's deadline is
    // absolute and should be based on the original offered time.
    [[nodiscard]] result<ReplicaTicket> try_submit_at(clock::time_point offered,const context& ctx,
                                                      std::span<const float> x) noexcept {
        if (!producer() || offered<clock::time_point{} || offered>clock::now()) return reject(status::invalid);
        auto lane=submit_;
        auto reason=status::busy;
        do {
            // Preserve the original absolute deadline for every admission
            // attempt. Only a definite refusal may visit the next engine.
            auto ticket=workers_[lane]->try_submit(ctx,x);
            if (ticket) {
                stamp(lane,*ticket)={offered,ctx.deadline};
                submit_=next(lane);
                return ReplicaTicket{lane,*ticket};
            }
            const auto fail=ticket.error();
            if (fail.sent!=delivery::not_sent || (fail.reason!=status::busy && fail.reason!=status::denied))
                return std::unexpected(fail);
            if (fail.reason==status::denied) reason=status::denied;
            lane=next(lane);
        } while (lane!=submit_);
        return reject(reason);
    }

    [[nodiscard]] std::expected<ReplicaCompletion,status> try_take() noexcept {
        return collect(nullptr);
    }
    // A consumer may inspect a certain result synchronously, without
    // reentering the service. Check delivery_late before using the decision.
    template<class Consumer>
        requires std::is_nothrow_invocable_r_v<bool,Consumer&,ReplicaTicket,std::span<const float>>
    [[nodiscard]] std::expected<ReplicaCompletion,status> try_consume(Consumer&& consumer) noexcept {
        return collect(consumer);
    }
    [[nodiscard]] result<void> cancel(ReplicaTicket ticket) noexcept {
        if (!producer() || ticket.replica>=replicas()) return reject(status::invalid);
        return workers_[ticket.replica]->cancel(ticket.slot);
    }
    [[nodiscard]] std::expected<void,status> close() noexcept {
        if (!producer()) return std::unexpected(status::invalid);
        for (auto& w:workers_) if (auto state=w->close(); !state) return state;
        return {};
    }

private:
    template<class Consumer>
    std::expected<ReplicaCompletion,status> collect(Consumer&& consumer) noexcept {
        if (!producer()) return std::unexpected(status::invalid);
        auto lane=take_;
        auto empty=status::closed;
        do {
            auto c=workers_[lane]->try_take();
            if (c) {
                const auto timing=stamp(lane,c->ticket);
                if constexpr (!std::is_same_v<Consumer,std::nullptr_t>) {
                    if (c->outcome && !c->uncertain) {
                        consuming_=true;
                        const bool valid=std::invoke(consumer,ReplicaTicket{lane,c->ticket},c->outcome->values());
                        consuming_=false;
                        if (!valid) c->outcome=std::unexpected(failure{status::invalid,delivery::replied});
                    }
                }
                const auto now=clock::now();
                c->elapsed_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(now-timing.offered).count();
                c->delivery_late=now>=timing.deadline;
                take_=next(lane);
                return ReplicaCompletion{{lane,c->ticket},std::move(*c)};
            }
            if (c.error()==status::busy) empty=status::busy;
            else if (c.error()!=status::closed) return std::unexpected(c.error());
            lane=next(lane);
        } while (lane!=take_);
        return std::unexpected(empty);
    }

};

} // namespace axon::inference
