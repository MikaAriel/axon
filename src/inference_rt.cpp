#include <axon/inference_rt.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace axon::inference {
namespace {
using Index = std::uint32_t;
using Budget = std::shared_ptr<memory::MemoryBudget>;
template<class T> using Pages = task::detail::SlotPages<T>;

auto reject(status reason) noexcept {
    return std::unexpected(failure{reason,delivery::not_sent});
}

std::size_t elements(std::size_t slots, std::size_t width) {
    // SlotPages indexes by uint32_t and limits its element count to SEM_VALUE_MAX.
    if (!slots || !width || slots > (SEM_VALUE_MAX-1u)/width)
        throw std::invalid_argument("invalid inference slot extent");
    return slots*width;
}

Budget bounded(const DeadlineOptions& options) {
    auto limit=options.slot_bytes;
    if (options.slots.budget) {
        auto stats=options.slots.budget->stats();
        if (stats.limit_bytes<=limit) return options.slots.budget;
        limit=std::min(limit,stats.limit_bytes-stats.reserved_bytes);
    }
    return std::make_shared<memory::MemoryBudget>(limit);
}
} // namespace

// Output leases share the mapping, never the worker or the engine. The sole
// producer claims slots. A lease can be released by a different thread.
struct detail::DeadlineStorage {
    static_assert(std::atomic<bool>::is_always_lock_free);
    memory::Reservation shared_charge;
    std::size_t width;
    Pages<float> output;
    Pages<std::atomic<bool>> occupied;

    DeadlineStorage(std::size_t n, const task::SlotOptions& cfg, const Budget& budget)
        : width(n), output(elements(cfg.slots,n),budget,cfg.realtime.lock_pools),
          occupied(cfg.slots,budget,cfg.realtime.lock_queue) {
        if (cfg.budget && cfg.budget!=budget) shared_charge=cfg.budget->reserve(bytes());
    }
    std::span<float> values(Index i) noexcept { return {&output[i*width],width}; }
    std::size_t bytes() const noexcept { return output.bytes()+occupied.bytes(); }
    void release(Index i) noexcept { occupied[i].store(false,std::memory_order_release); }
};

ResultLease::ResultLease(const std::shared_ptr<detail::DeadlineStorage>& storage, Index i) noexcept
    : storage_(storage), index_(i) {}

ResultLease::~ResultLease() {
    if (storage_) storage_->release(index_);
}

ResultLease& ResultLease::operator=(ResultLease&& other) noexcept {
    if (this!=&other) {
        if (storage_) storage_->release(index_);
        storage_=std::move(other.storage_);
        index_=other.index_;
    }
    return *this;
}

std::span<const float> ResultLease::values() const & noexcept {
    return storage_ ? storage_->values(index_) : std::span<const float>{};
}

struct DeadlineService::State {
    struct Request {
        Index buffer{};
        bool uncertain{};
        clock::time_point offered{},publish_begin{},deadline{};
    };
    Engine engine;
    std::uint64_t admission; // read only by the producer
    const std::size_t width, slots;
    memory::Reservation shared_charge;
    std::shared_ptr<detail::DeadlineStorage> storage;
    Pages<float> inputs;
    Pages<Request> pending;
    Index outstanding{}, next{};
    bool closed{};
    // Destroy the worker before all mappings it may still use.
    task::SlotWorker<Index,Index> worker;
    const std::uint64_t producer=task::detail::slot_producer;

    State(Engine e, DeadlineOptions cfg, const Budget& budget)
        : engine(std::move(e)), admission(cfg.admission_ns), width(engine.input().size()),
          slots(cfg.slots.slots),
          storage(std::make_shared<detail::DeadlineStorage>(engine.output().size(),cfg.slots,budget)),
          inputs(elements(slots,width),budget,cfg.slots.realtime.lock_pools),
          pending(slots,budget,cfg.slots.realtime.lock_queue),
          worker({slots,cfg.slots.worker_cpu,cfg.slots.realtime,budget},
                 [this](const context&,Index i,task::SlotTicket) {
                     engine.run(input(i),storage->values(i));
                     return i;
                 }) {
        if (cfg.slots.budget && cfg.slots.budget!=budget)
            shared_charge=cfg.slots.budget->reserve(bytes()-storage->bytes());
    }
    std::span<float> input(Index i) noexcept { return {&inputs[i*width],width}; }
    std::size_t bytes() const noexcept {
        return storage->bytes()+inputs.bytes()+pending.bytes()+worker.reserved_bytes();
    }

    std::optional<status> refuse(const context& ctx,clock::time_point now) const noexcept {
        if (closed) return status::closed;
        if (ctx.stop.stop_requested()) return status::cancelled;
        if (now>=ctx.deadline) return status::expired;
        if (outstanding==slots) return status::busy;
        const auto left=std::chrono::duration_cast<std::chrono::nanoseconds>(ctx.deadline-now).count();
        // Keep equality out of the admitted interval and avoid time overflow.
        if (admission && (left<=0 || admission>std::uint64_t(left-1)/(outstanding+1)))
            return status::denied;
        return {};
    }
};

DeadlineService::DeadlineService(Engine engine, DeadlineOptions options) {
    if (engine.replay_requested() || options.slots.realtime.scheduler!=task::Scheduler::normal)
        throw std::invalid_argument("deadline inference requires a non-replay plan and normal worker");
    state_=std::make_unique<State>(std::move(engine),options,bounded(options));
}
DeadlineService::~DeadlineService()=default;
void DeadlineService::tighten_admission(std::uint64_t observed_ns) noexcept {
    if (observed_ns>state_->admission) state_->admission=observed_ns;
}

result<task::SlotTicket> DeadlineService::try_submit(const context& ctx,
                                                     std::span<const float> x) noexcept {
    auto& s=*state_;
    const auto address=reinterpret_cast<std::uintptr_t>(x.data());
    if (s.producer!=task::detail::slot_producer || x.size()!=s.width || !address ||
        address%alignof(float) || address>UINTPTR_MAX-x.size_bytes()) return reject(status::invalid);
    const auto offered=clock::now();
    if (auto reason=s.refuse(ctx,offered)) return reject(*reason);

    // Pool indices are independent of ticket indices. Retaining one old
    // result does not stall reuse of the other slots after the queue wraps.
    Index i=s.next;
    while (s.storage->occupied[i].load(std::memory_order_acquire)) {
        i=i+1==s.slots ? 0 : i+1;
        if (i==s.next) return reject(status::busy);
    }
    std::memcpy(s.input(i).data(),x.data(),x.size_bytes());
    // The worker owns its exact enqueue timestamp. Bracket it here and
    // at the producer's return without delaying publication on the worker.
    const auto publish_begin=clock::now();
    if (auto reason=s.refuse(ctx,publish_begin)) return reject(*reason);
    // Only this thread can take completions or make another submission.
    auto ticket=s.worker.try_submit(ctx,i);
    if (ticket) {
        s.pending[ticket->index]={i,false,offered,publish_begin,ctx.deadline};
        s.storage->occupied[i].store(true,std::memory_order_relaxed);
        s.next=i+1==s.slots ? 0 : i+1;
        ++s.outstanding;
    }
    return ticket;
}

std::expected<DeadlineCompletion,status> DeadlineService::try_take() noexcept {
    auto& s=*state_;
    auto c=s.worker.try_take();
    if (!c) return std::unexpected(c.error());
    --s.outstanding;
    const auto pending=s.pending[c->ticket.index];
    const auto taken=clock::now();
    const auto elapsed=std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        taken-pending.offered).count());
    if (!c->outcome) {
        s.storage->release(pending.buffer);
        auto error=c->outcome.error();
        return DeadlineCompletion{c->ticket,std::unexpected(error),c->queue_ns,c->service_ns,
                                  c->late,pending.uncertain || error.sent==delivery::uncertain,
                                  pending.publish_begin,elapsed,taken>=pending.deadline};
    }
    return DeadlineCompletion{c->ticket,ResultLease(s.storage,pending.buffer),
                              c->queue_ns,c->service_ns,c->late,pending.uncertain,
                              pending.publish_begin,elapsed,taken>=pending.deadline};
}

result<void> DeadlineService::cancel(task::SlotTicket ticket) noexcept {
    auto r=state_->worker.cancel(ticket);
    if (!r && r.error().sent==delivery::uncertain) state_->pending[ticket.index].uncertain=true;
    return r;
}

std::expected<void,status> DeadlineService::close() noexcept {
    auto r=state_->worker.close();
    if (r) state_->closed=true;
    return r;
}

std::size_t DeadlineService::reserved_bytes() const noexcept { return state_->bytes(); }
std::string DeadlineService::diagnostics() const { return state_->engine.diagnostics(); }
void DeadlineService::background(std::span<const float> x,std::span<float> y) {
    state_->engine.background(x,y);
}

} // namespace axon::inference
