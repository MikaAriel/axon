#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <utility>

namespace axon::memory {

// Explicit accounting for managed storage. Counts allocator requests, not
// resident pages, libc bookkeeping or allocations in external libraries.
struct BudgetStats {
    std::size_t limit_bytes{}, reserved_bytes{}, peak_bytes{}, failures{}, last_shortfall_bytes{};
};

namespace detail {
struct BudgetState {
    std::mutex mutex;
    std::mutex calibration;
    BudgetStats stats;

    explicit BudgetState(std::size_t limit) : stats{limit} {}
    void charge(std::size_t bytes) {
        std::lock_guard lock(mutex);
        const auto remaining = stats.limit_bytes - stats.reserved_bytes;
        if (bytes > remaining) {
            ++stats.failures;
            stats.last_shortfall_bytes = bytes - remaining;
            throw std::bad_alloc{};
        }
        stats.reserved_bytes += bytes;
        stats.peak_bytes = std::max(stats.peak_bytes, stats.reserved_bytes);
    }
    void release(std::size_t bytes) noexcept {
        std::lock_guard lock(mutex);
        stats.reserved_bytes -= bytes;
    }
};
} // namespace detail

// Place the reservation before the storage it protects, so the bytes are
// released only after storage destruction. Tokens can outlive their budget.
class Reservation {
    std::shared_ptr<detail::BudgetState> state_;
    std::size_t bytes_{};
    friend class MemoryBudget;
    Reservation(std::shared_ptr<detail::BudgetState> state, std::size_t bytes)
        : state_(std::move(state)), bytes_(bytes) { state_->charge(bytes); }
public:
    Reservation() noexcept = default;
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    Reservation(Reservation&& other) noexcept
        : state_(std::move(other.state_)), bytes_(std::exchange(other.bytes_, 0)) {}
    Reservation& operator=(Reservation&& other) noexcept {
        if (this != &other) {
            reset();
            state_ = std::move(other.state_);
            bytes_ = std::exchange(other.bytes_, 0);
        }
        return *this;
    }
    ~Reservation() { reset(); }
    void reset() noexcept {
        if (state_) {
            state_->release(bytes_);
            bytes_ = 0;
            state_.reset();
        }
    }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
};

template<class T> class BudgetAllocator;

// Copies refer to the same accounting domain. A zero limit permits only
// zero-byte reservations. Absence of a budget is expressed by a null handle.
class MemoryBudget {
    const std::shared_ptr<detail::BudgetState> state_;
    template<class> friend class BudgetAllocator;
public:
    explicit MemoryBudget(std::size_t limit)
        : state_(std::make_shared<detail::BudgetState>(limit)) {}
    [[nodiscard]] Reservation reserve(std::size_t bytes) const {
        return Reservation(state_, bytes);
    }
    [[nodiscard]] BudgetStats stats() const {
        std::lock_guard lock(state_->mutex);
        return state_->stats;
    }
    [[nodiscard]] std::mutex& calibration_mutex() const noexcept { return state_->calibration; }
};

// Container storage and allocate_shared control blocks are charged at their
// real requested sizes, including transient capacity during vector growth.
template<class T>
class BudgetAllocator {
    std::shared_ptr<detail::BudgetState> state_;
    template<class> friend class BudgetAllocator;
public:
    using value_type = T;
    BudgetAllocator() noexcept = default;
    // An allocator copied from an rvalue must leave the source able to
    // deallocate its original storage against the same budget.
    BudgetAllocator(const BudgetAllocator&) noexcept = default;
    BudgetAllocator& operator=(const BudgetAllocator&) noexcept = default;
    explicit BudgetAllocator(const std::shared_ptr<MemoryBudget>& budget) noexcept
        : state_(budget ? budget->state_ : nullptr) {}
    template<class U> BudgetAllocator(const BudgetAllocator<U>& other) noexcept : state_(other.state_) {}
    template<class U> bool operator==(const BudgetAllocator<U>& other) const noexcept {
        return state_ == other.state_;
    }
    [[nodiscard]] T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_array_new_length{};
        if (state_) state_->charge(n * sizeof(T));
        try {
            return std::allocator<T>{}.allocate(n);
        } catch (...) {
            if (state_) state_->release(n * sizeof(T));
            throw;
        }
    }
    void deallocate(T* ptr, std::size_t n) noexcept {
        std::allocator<T>{}.deallocate(ptr, n);
        if (state_) state_->release(n * sizeof(T));
    }
};
} // namespace axon::memory
