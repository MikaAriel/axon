#pragma once

#include "inference.hpp"
#include "task/slot_worker.hpp"

namespace axon::inference {

struct DeadlineOptions {
    task::SlotOptions slots{};
    // Estimate for one complete worker request. Zero disables the estimate.
    // Reserve this much time for each uncollected ticket and the new request.
    // Reject with status::denied when remaining time does not exceed the
    // estimate. The policy offers no worst-case execution guarantee.
    std::uint64_t admission_ns{};
    // Total page-rounded queue, bookkeeping and I/O storage. Engine memory,
    // worker stack and application-owned input are separate.
    std::size_t slot_bytes = 256u << 20;
};

namespace detail { struct DeadlineStorage; }

// Move-only. A retained result occupies one slot, even after try_take. A view
// expires when the lease is released. The lease may outlive the service.
// Release any surviving leases outside a deadline after destroying the service.
class ResultLease {
    friend class DeadlineService;
    std::shared_ptr<detail::DeadlineStorage> storage_;
    std::uint32_t index_;
    ResultLease(const std::shared_ptr<detail::DeadlineStorage>&, std::uint32_t) noexcept;
public:
    ResultLease(ResultLease&&) noexcept = default;
    ResultLease& operator=(ResultLease&&) noexcept;
    ~ResultLease();
    [[nodiscard]] std::span<const float> values() const & noexcept;
    std::span<const float> values() const && = delete;
};

struct DeadlineCompletion {
    task::SlotTicket ticket;
    result<ResultLease> outcome;
    std::uint64_t queue_ns, service_ns;
    // Preserve the outcome independently of execution crossing the deadline
    // or a cancellation with uncertain delivery. Check observation time too.
    bool late, uncertain;
    // Dispatch starts no earlier than this host-side attempt to enqueue.
    clock::time_point publish_begin{};
    // Submission to collection for DeadlineService. Session includes producer
    // lag from try_submit_at and any try_consume application callback.
    std::uint64_t elapsed_ns{};
    bool delivery_late{};
};

// Construct on the sole producer thread outside a deadline. try_submit copies
// the packed input. Submission, cancellation and ordered collection never wait
// for the engine. Consume every accepted ticket, including cancelled requests.
// All execution runs on one normal-priority worker. Replay plans are rejected.
// Join other callers before destruction, which drains work and may block.
class DeadlineService {
public:
    explicit DeadlineService(Engine, DeadlineOptions = {});
    ~DeadlineService();
    [[nodiscard]] result<task::SlotTicket> try_submit(const context&, std::span<const float>) noexcept;
    [[nodiscard]] std::expected<DeadlineCompletion, status> try_take() noexcept;
    [[nodiscard]] result<void> cancel(task::SlotTicket) noexcept;
    [[nodiscard]] std::expected<void, status> close() noexcept;
    [[nodiscard]] std::size_t reserved_bytes() const noexcept;

    // Non-RT only. Forward a synchronous request from a separate bulk caller.
    void background(std::span<const float> input, std::span<float> output);
    // Call after collection with both lanes idle, outside a deadline.
    [[nodiscard]] std::string diagnostics() const;
private:
    friend class Session;
    // Sole producer, after calibration and before exposing a prepared Session.
    void tighten_admission(std::uint64_t observed_ns) noexcept;
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace axon::inference
