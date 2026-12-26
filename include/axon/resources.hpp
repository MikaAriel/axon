#pragma once

#include "memory/budget.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <span>

namespace axon {
namespace detail { struct ArrayState; }

// Shared explicitly by co-located runtimes. CPU ownership is cooperative
// within this domain, independent of Linux scheduling and cgroup enforcement.
class RuntimeResources {
    struct State;
    std::shared_ptr<State> state_;
    friend class Runtime;
    friend class ArrayContext;
    friend struct detail::ArrayState;
    std::shared_ptr<memory::MemoryBudget> region(int device, std::size_t limit) const;
    [[nodiscard]] std::shared_ptr<void> claim(std::span<const int> cpus, std::size_t quota) const;
public:
    explicit RuntimeResources(std::shared_ptr<memory::MemoryBudget> memory);
    [[nodiscard]] std::shared_ptr<memory::MemoryBudget> budget() const noexcept;
};

namespace detail {
// Admission for concurrent numeric and integer batches and threaded BLAS.
// Does not create threads or change the host's affinity.
class CpuSlots {
    std::atomic<std::size_t> available_;
public:
    explicit CpuSlots(std::size_t limit) : available_(limit) {}
    [[nodiscard]] bool try_acquire(std::size_t n) noexcept {
        auto remaining = available_.load(std::memory_order_relaxed);
        while (n <= remaining) {
            if (available_.compare_exchange_weak(remaining, remaining - n,
                                                std::memory_order_relaxed)) return true;
        }
        return false;
    }
    void release(std::size_t n) noexcept { available_.fetch_add(n, std::memory_order_relaxed); }
};
}
} // namespace axon
