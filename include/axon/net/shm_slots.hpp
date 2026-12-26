#pragma once

#include "types.hpp"
#include "../memory/budget.hpp"

#include <memory>

namespace axon::bulk {

// Experimental, independent of Bulk v1. Both sides must opt in and already
// trust the application at the other end of the private UNIX socket.
// Read-only mapping prevents accidental writes. It cannot make a malicious
// producer immutable or revoke a deliberately retained reader's view.
enum class SlotRole { producer, consumer };
struct SlotOptions {
    std::size_t slots, slot_bytes;
    std::shared_ptr<memory::MemoryBudget> shm_budget;
};
struct Loan {
    std::uint64_t generation, slot, sequence, bytes;
    bool operator==(const Loan&) const = default;
};
struct LoanReply {
    Loan loan;
    std::uint64_t reply;
};

class TrustedSlots {
    struct State;
    std::unique_ptr<State> state_;
    friend class SlotHub;
    [[nodiscard]] bool idle_producer() const noexcept;
    void interrupt() noexcept;
public:
    // Takes ownership of a dedicated, connected AF_UNIX SOCK_SEQPACKET fd,
    // including on failure. Construct the two endpoints concurrently.
    // Each side charges the entire mapping to its own required budget.
    TrustedSlots(int fd, SlotRole, SlotOptions, context);
    ~TrustedSlots();
    TrustedSlots(const TrustedSlots&) = delete;
    TrustedSlots& operator=(const TrustedSlots&) = delete;

    // Single owner. Concurrent/reentrant operations fail with busy.
    // The producer writes exactly the requested bytes before returning.
    // Its writable span expires on return. Busy never overwrites a live loan.
    [[nodiscard]] result<Loan> publish(context, std::size_t bytes, const Producer&);
    [[nodiscard]] result<LoanReply> acknowledge(context);
    // The consumer must finish all reads before the handler returns.
    [[nodiscard]] result<LoanReply> consume(context, const Handler&);
    // Loss, timeout or invalid traffic while awaiting a reply invalidates
    // the full generation. Reconnect using a fresh socket and mapping.
    [[nodiscard]] bool quarantined() const noexcept;
};

}  // namespace axon::bulk
