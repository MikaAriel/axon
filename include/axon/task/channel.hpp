// All users must finish before destruction.
#pragma once

#include "../core.hpp"

#include <condition_variable>
#include <cstddef>
#include <expected>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace axon::task {

// Use small values or owning handles. Moves and moved-from destructors run
// under the mutex and must never block or call back into the channel.
template<class T>
class channel {
    static_assert(std::is_nothrow_move_constructible_v<T>);
    static_assert(std::is_nothrow_destructible_v<T>);
    struct slot {
        std::optional<T> value;
        std::size_t bytes = 0;
    };
    std::vector<slot> slots_;
    const std::size_t budget_;
    std::size_t head_ = 0, tail_ = 0, count_ = 0, queued_bytes_ = 0;
    bool closed_ = false;
    std::mutex mutex_;
    std::condition_variable_any ready_;

public:
    // Bytes of fixed queue storage per element, excluding its referenced data.
    static constexpr std::size_t slot_bytes = sizeof(slot);

    channel(std::size_t capacity, std::size_t byte_budget)
        : slots_(capacity), budget_(byte_budget) {
        if (!capacity) throw std::invalid_argument("empty channel capacity");
    }

    // Only wait for the mutex. Rejections leave a named message untouched.
    // Charge external storage separately from the preallocated slots.
    [[nodiscard]] std::expected<void, status> try_send(T&& message, std::size_t bytes) {
        {
            std::lock_guard lock(mutex_);
            if (closed_) return std::unexpected(status::closed);
            if (bytes > budget_) return std::unexpected(status::invalid);
            if (count_ == slots_.size() || bytes > budget_ - queued_bytes_)
                return std::unexpected(status::busy);
            auto& entry = slots_[tail_];
            entry.value.emplace(std::move(message));
            entry.bytes = bytes;
            if (++tail_ == slots_.size()) tail_ = 0;
            ++count_;
            queued_bytes_ += bytes;
        }
        ready_.notify_one();
        return {};
    }

    // Dedicated consumer. Cancellation or expiry never consumes an item.
    [[nodiscard]] std::expected<T, status> receive(context ctx) {
        std::unique_lock lock(mutex_);
        if (!count_ && !closed_)
            ready_.wait_until(lock, ctx.stop, ctx.deadline,
                              [&] { return count_ != 0 || closed_; });
        const bool cancelled = ctx.stop.stop_requested();
        if (cancelled || clock::now() >= ctx.deadline) {
            // Another waiter may need the wakeup that brought us here.
            if (count_) ready_.notify_one();
            return std::unexpected(cancelled ? status::cancelled : status::expired);
        }
        if (!count_) return std::unexpected(status::closed);
        auto& entry = slots_[head_];
        T message(std::move(*entry.value));
        entry.value.reset();
        queued_bytes_ -= entry.bytes;
        if (++head_ == slots_.size()) head_ = 0;
        --count_;
        return message;
    }

    // Reject new sends and let receivers drain previously accepted messages.
    void close() {
        {
            std::lock_guard lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }
};
}  // namespace axon::task
