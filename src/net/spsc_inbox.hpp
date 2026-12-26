#pragma once

#include <axon/core.hpp>

#include <sys/mman.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>

namespace axon::bulk::detail {

// One producer (the creating thread) and one dedicated consumer. Publication
// and close share a single atomic word, so a close racing with a send either
// drains that item or leaves it with the producer. Positions wrap at 2*N,
// including for non-power-of-two capacities. No spare slot is required.
template<class T>
class SpscInbox {
    static_assert(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>);
    using Index = std::uint32_t;
    static_assert(std::atomic<Index>::is_always_lock_free);
    static constexpr Index closed = Index{1} << 31;
    struct Slot {
        std::optional<T> value;
        std::size_t bytes{};
    };
    struct Unmap {
        std::size_t count;
        void operator()(Slot* slots) const noexcept {
            std::destroy_n(slots, count);
            ::munmap(slots, count * sizeof(Slot));
        }
    };
    using Storage = std::unique_ptr<Slot[], Unmap>;
    static Storage allocate(std::size_t size, bool lock) {
        if (!size || size >= closed / 2 || size > SIZE_MAX / sizeof(Slot))
            throw std::invalid_argument("invalid SPSC capacity");
        // Dedicated pages prevent munlock from affecting another allocation.
        const auto bytes = size * sizeof(Slot);
        auto* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        static_assert(std::is_nothrow_default_constructible_v<Slot>);
        std::uninitialized_value_construct_n(static_cast<Slot*>(p), size);
        Storage storage(static_cast<Slot*>(p), Unmap{size});
        if (lock && ::mlock(p, bytes) != 0)
            throw std::system_error(errno, std::generic_category(), "SPSC queue mlock");
        return storage;
    }
    // Thread IDs may be reused after exit. Assign an identity during setup,
    // without allocating or updating a shared counter during submission.
    static inline thread_local std::uint64_t token_{};
    static std::uint64_t producer_token() {
        static std::atomic<std::uint64_t> next{};
        if (!token_) {
            auto value = next.load(std::memory_order_relaxed);
            do {
                if (value == UINT64_MAX) throw std::overflow_error("SPSC producer identity exhausted");
            } while (!next.compare_exchange_weak(value, value + 1, std::memory_order_relaxed));
            token_ = value + 1;
        }
        return token_;
    }
    Storage slots_;
    const Index capacity_;
    const std::size_t budget_;
    const std::uint64_t producer_ = producer_token();
    alignas(64) std::atomic<Index> head_{};
    std::atomic<std::size_t> released_bytes_{};
    alignas(64) std::atomic<Index> tail_{};
    std::size_t submitted_bytes_{};

    Index advance(Index pos) const noexcept { return pos + 1 == 2 * capacity_ ? 0 : pos + 1; }

public:
    static constexpr std::size_t slot_bytes = sizeof(Slot);

    SpscInbox(std::size_t size, std::size_t budget, bool lock = false)
        : slots_(allocate(size, lock)), capacity_(static_cast<Index>(size)), budget_(budget) {}
    bool on_producer() const noexcept { return token_ == producer_; }

    std::expected<void, status> try_send(T&& message, std::size_t bytes) noexcept {
        if (!on_producer()) return std::unexpected(status::invalid);
        auto tail = tail_.load(std::memory_order_relaxed);
        if (tail & closed) return std::unexpected(status::closed);
        if (bytes > budget_) return std::unexpected(status::invalid);
        const auto head = head_.load(std::memory_order_acquire);
        // Unsigned byte counters may wrap. Their difference is bounded by
        // the byte budget. Reading a stale release can only reject a send.
        const auto used = submitted_bytes_ - released_bytes_.load(std::memory_order_acquire);
        if ((tail != head && tail % capacity_ == head % capacity_) || bytes > budget_ - used)
            return std::unexpected(status::busy);
        auto& slot = slots_[tail % capacity_];
        slot.bytes = bytes;
        slot.value.emplace(std::move(message));
        if (!tail_.compare_exchange_strong(tail, advance(tail), std::memory_order_release,
                                           std::memory_order_relaxed)) {
            message = std::move(*slot.value);
            slot.value.reset();
            return std::unexpected(status::closed);
        }
        submitted_bytes_ += bytes;
        tail_.notify_one();
        return {};
    }

    std::expected<T, status> receive() noexcept {
        const auto head = head_.load(std::memory_order_relaxed);
        for (;;) {
            const auto tail = tail_.load(std::memory_order_acquire);
            if (head != (tail & ~closed)) break;
            if (tail & closed) return std::unexpected(status::closed);
            tail_.wait(tail, std::memory_order_acquire);
        }
        auto& slot = slots_[head % capacity_];
        T value(std::move(*slot.value));
        slot.value.reset();
        const auto total = released_bytes_.load(std::memory_order_relaxed);
        released_bytes_.store(total + slot.bytes, std::memory_order_release);
        head_.store(advance(head), std::memory_order_release);
        return value;
    }

    void close() noexcept {
        tail_.fetch_or(closed, std::memory_order_release);
        tail_.notify_one();
    }
};
} // namespace axon::bulk::detail
