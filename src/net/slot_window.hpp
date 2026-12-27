#pragma once

#include <axon/net/shm_slots.hpp>

#include <cstdint>
#include <limits>

namespace axon::bulk::detail {

// Each endpoint owns its counters. Only the publication marker is shared
// across processes, so a 32-bit target needs no interprocess 64-bit atomics.
struct SlotWindow {
    std::uint64_t next = 1;
    std::uint64_t oldest = 1;

    bool idle() const noexcept { return next == oldest; }
    bool full(std::size_t slots) const noexcept { return next - oldest == slots; }
    // Reserve the terminal counter value for draining outstanding loans.
    bool exhausted() const noexcept { return next == std::numeric_limits<std::uint64_t>::max(); }

    std::uint32_t marker() const noexcept { return static_cast<std::uint32_t>(next); }
    Loan issue(std::uint64_t generation, std::size_t slots, std::size_t size) const noexcept {
        return {generation, (next - 1) % slots, next, size};
    }
    bool matches(const Loan& loan, std::uint64_t generation, std::size_t slots,
                 std::size_t capacity) const noexcept {
        return !exhausted() && loan.bytes && loan.bytes <= capacity &&
               loan == issue(generation, slots, loan.bytes);
    }
    bool matches_ack(const Loan& loan, std::uint64_t generation, std::size_t slots,
                     std::uint64_t length) const noexcept {
        return !idle() && loan == Loan{generation, (oldest - 1) % slots, oldest, length};
    }
};

}  // namespace axon::bulk::detail
