#pragma once

#include "shm_slots.hpp"

#include <expected>
#include <span>
#include <vector>

namespace axon::bulk {

// Experimental fixed fan-out. Give each subscriber a distinct, already
// negotiated, idle producer. Its mapping remains charged to its SHM budget.
// Replacement after a disconnect requires a fresh generation and a new hub.
class SlotHub {
    struct State;
    std::shared_ptr<State> state_;
public:
    static constexpr std::size_t max_subscribers = 32;
    // Preallocate 1..32 waiting entries per subscriber (plus one active job).
    // The managed budget covers queue storage and hub/worker metadata. Frame
    // copies share the original payload, which retains its original accounting.
    SlotHub(std::vector<std::unique_ptr<TrustedSlots>> producers, std::size_t queue_slots,
            std::shared_ptr<memory::MemoryBudget> managed_budget);
    ~SlotHub();
    SlotHub(const SlotHub&) = delete;
    SlotHub& operator=(const SlotHub&) = delete;
    [[nodiscard]] std::size_t subscribers() const noexcept;

    // Multiple callers may publish concurrently, each with its own output.
    // A structural error rejects the entire call and leaves outcomes untouched.
    // Otherwise each output corresponds to one producer in constructor order.
    // Success means all outcomes are ready, including per-target failures.
    // Never retries. One copy per accepted subscriber into its private mapping.
    [[nodiscard]] std::expected<void, status> publish(
        context, const Frame&, std::span<result<LoanReply>> outcomes);

    // Concurrent close interrupts outstanding ACKs. Finish all callers before
    // destruction. A loan already published can have uncertain delivery.
    void close() noexcept;
};
}  // namespace axon::bulk
