#pragma once

#include <atomic>
#include <memory>
#include <type_traits>

namespace axon::task {

// One winner for one logical request. Use redundant execution only for
// pure, idempotent work. Publication neither cancels the other contenders
// nor guarantees completion before a deadline.
//
// Each caller finishes writing its candidate before publication. Keep the
// winning object immutable at a stable address until every reader is done.
// The slot borrows the result. Destroy or reconstruct the slot only after
// all contenders and readers have stopped accessing it.
template<class T>
class FirstResult {
    static_assert(std::is_object_v<T> && !std::is_volatile_v<T>);
    static_assert(std::atomic<const T*>::is_always_lock_free,
                  "FirstResult requires lock-free pointer atomics");
    std::atomic<const T*> winner_{nullptr};

public:
    [[nodiscard]] bool try_publish(const T& candidate) noexcept {
        const T* empty = nullptr;
        return winner_.compare_exchange_strong(empty, std::addressof(candidate),
                                               std::memory_order_release,
                                               std::memory_order_relaxed);
    }
    bool try_publish(const T&&) = delete;

    // Acquire the winner's completed writes, or return null if still pending.
    [[nodiscard]] const T* get() const noexcept {
        return winner_.load(std::memory_order_acquire);
    }
};
}  // namespace axon::task
