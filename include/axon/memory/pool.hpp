#pragma once

#include "../core/result.hpp"
#include "frame.hpp"
#include "budget.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace axon::memory {

inline constexpr std::size_t block_alignment = 64;

// Classes are strictly increasing multiples of 64 bytes. initial == limit
// gives a fully preallocated class. Empty classes never borrow larger slots.
struct SizeClass {
    std::size_t bytes, initial, limit;
};

void validate_pool(std::span<const SizeClass> classes);

struct PoolStats {
    // Byte counters charge whole payload blocks, excluding metadata.
    std::size_t limit_bytes{}, reserved_bytes{}, in_use_bytes{}, peak_bytes{};
    std::size_t in_use_blocks{}, hits{}, misses{}, growths{};
    // Local pools only. Each batch collects one or more remote final releases.
    std::size_t remote_returns{}, return_batches{};
    // Free blocks held by opt-in shared-pool worker caches are reclaimable.
    std::size_t cached_blocks{}, cache_hits{}, cache_reclaims{};
};

// Per-call sender counters. PoolStats::return_batches instead counts drains
// at the receiving pool, which can coalesce several publications.
struct FrameReturnStats {
    std::size_t final_releases{}, publishes{}, cas_retries{}, peak_batch_bytes{};
};

namespace detail { struct PoolState; struct Bin; }

// One mutable owner. All borrowed spans expire on freeze or release.
class Buffer {
    detail::Block* block_;
    explicit Buffer(detail::Block* block) noexcept : block_(block) {}
    friend class Pool;
public:
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept : block_(std::exchange(other.block_, nullptr)) {}
    Buffer& operator=(Buffer&& other) noexcept;
    ~Buffer();
    [[nodiscard]] std::span<std::byte> bytes() & noexcept;
    [[nodiscard]] std::size_t capacity() const noexcept;
    [[nodiscard]] bulk::Frame freeze() && noexcept {
        bulk::Frame frame;
        frame.pooled_ = detail::BlockRef(std::exchange(block_, nullptr));
        return frame;
    }
};

// A typed lease runs the destructor before making the storage available
// again. Moving the lease never moves T (e.g. an object containing a mutex).
template<class T>
class Object {
    Buffer storage_;
    T* value_;
    friend class Pool;
    template<class... Args>
    explicit Object(Buffer storage, Args&&... args)
        : storage_(std::move(storage)),
          value_(std::construct_at(reinterpret_cast<T*>(storage_.bytes().data()),
                                   std::forward<Args>(args)...)) {}
public:
    Object(Object&& other) noexcept
        : storage_(std::move(other.storage_)), value_(std::exchange(other.value_, nullptr)) {}
    Object& operator=(Object&& other) noexcept {
        if (this != &other) {
            if (value_) std::destroy_at(value_);
            storage_ = std::move(other.storage_);
            value_ = std::exchange(other.value_, nullptr);
        }
        return *this;
    }
    ~Object() { if (value_) std::destroy_at(value_); }
    [[nodiscard]] T* get() const noexcept { return value_; }
    [[nodiscard]] T* operator->() const noexcept { return value_; }
    [[nodiscard]] T& operator*() const noexcept { return *value_; }
};

// Copies share the same budget. Outstanding buffers and frames can outlive
// the pool handle and may be returned from any thread.
class Pool {
    std::shared_ptr<detail::PoolState> state_;
    friend class WorkerCache;
public:
    explicit Pool(std::span<const SizeClass> classes, std::shared_ptr<MemoryBudget> budget = {});
    Pool(std::initializer_list<SizeClass> classes, std::shared_ptr<MemoryBudget> budget = {})
        : Pool(std::span(classes), std::move(budget)) {}

    // Bind acquisition to the creating thread. Copies preserve that binding,
    // even after the thread exits. Releasing leases and stats() work anywhere.
    // Remote returns are collected together on acquisition or stats().
    [[nodiscard]] static Pool local(std::span<const SizeClass> classes,
                                    std::shared_ptr<MemoryBudget> budget = {});
    [[nodiscard]] static Pool local(std::initializer_list<SizeClass> classes,
                                    std::shared_ptr<MemoryBudget> budget = {}) {
        return local(std::span(classes), std::move(budget));
    }

    // Setup only, for an idle fixed pool. Move payloads to dedicated locked
    // pages retained through the last outstanding lease. Throws on failure.
    void lock_pages();
    // Invalid size or wrong thread -> invalid, exhausted -> busy, growth failure -> internal.
    // Writable bytes start at zero. No fallback to another class or the heap.
    [[nodiscard]] std::expected<Buffer, status> try_acquire(std::size_t size) const;
    // All-or-nothing. Acquire needs empty output slots. Release requires
    // live, exclusively writable buffers from this pool, on any thread.
    [[nodiscard]] std::expected<void, status> try_acquire_batch(
        std::size_t size, std::span<std::optional<Buffer>> slots) const;
    [[nodiscard]] std::expected<void, status> release_batch(
        std::span<std::optional<Buffer>> slots) const;
    // Consume this pool's frames, including copies. Invalid input leaves
    // every frame intact. Only final references recycle their blocks.
    // A remote thread publishes at most 32 inputs at a time, including
    // the last partial batch before returning. No deferred thread cache.
    static constexpr std::size_t max_frame_batch = 32;
    [[nodiscard]] std::expected<FrameReturnStats, status> release_frames(
        std::span<bulk::Frame> frames, std::size_t batch_size = max_frame_batch) const;
    // Producer runs without the pool lock. Exceptions propagate after returning the block.
    [[nodiscard]] std::expected<bulk::Frame, status> try_frame(
        std::size_t size, const bulk::Producer& fill) const;
    // Copy the complete payload once. No mutable, uninitialized storage escapes.
    // Keep both input ranges readable until return. Their sum must be nonzero.
    [[nodiscard]] std::expected<bulk::Frame, status> copy_body(
        bulk::Bytes prefix, bulk::Bytes body) const;
    [[nodiscard]] std::expected<bulk::Frame, status> copy_body(bulk::Bytes body) const {
        return copy_body({}, body);
    }
    template<class T, class... Args>
    [[nodiscard]] std::expected<Object<T>, status> try_make(Args&&... args) const {
        static_assert(alignof(T) <= block_alignment && std::is_nothrow_destructible_v<T>);
        auto buffer = try_acquire(sizeof(T));
        if (!buffer) return std::unexpected(buffer.error());
        return Object<T>(std::move(*buffer), std::forward<Args>(args)...);
    }
    [[nodiscard]] PoolStats stats() const;
};

// Register one thread's bounded, reclaimable cache for a shared-pool class.
// Use one scoped instance per worker and class. Registration itself reserves
// no payload. Ordinary Pool calls on that worker use the cache automatically.
class WorkerCache {
    friend struct detail::PoolState;
    std::shared_ptr<detail::PoolState> state_;
    detail::Bin* bin_;
    detail::Block* head_{};
    std::size_t count_{}, limit_;
    std::uint64_t creator_;
    WorkerCache* next_{};
public:
    WorkerCache(const Pool& pool, std::size_t size, std::size_t capacity);
    ~WorkerCache();
    WorkerCache(const WorkerCache&) = delete;
    WorkerCache& operator=(const WorkerCache&) = delete;
    void flush();
};
}  // namespace axon::memory
