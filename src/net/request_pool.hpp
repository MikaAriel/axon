#pragma once

#include <axon/net/types.hpp>

#include <atomic>
#include <memory>
#include <new>
#include <expected>
#include <utility>

namespace axon::bulk::detail {
using Completion = std::promise<result<Receipt>>;

// One preallocated block per ask, including the allocator's metadata. Standard
// libraries may split a promise into a control block and separate result.
// A future (including .share()) may keep both alive after Peer destruction.
inline constexpr std::size_t request_bytes = 256;

// For calibration planning. Zero selects the default Peer capacity.
std::size_t queue_storage_bytes(std::size_t slots);

class RequestStorage {
    memory::Buffer block_;
    std::size_t cursor_ = sizeof(RequestStorage);
    std::atomic<unsigned> outstanding_{1};  // constructor's initial pin
public:
    explicit RequestStorage(memory::Buffer buffer) noexcept : block_(std::move(buffer)) {}

    // Only the promise constructor allocates. The provider and user may
    // destroy the resulting allocations on different threads.
    void* allocate(std::size_t bytes, std::size_t alignment) {
        void* p = block_.bytes().data() + cursor_;
        auto space = request_bytes - cursor_;
        if (!std::align(alignment, bytes, p, space)) throw std::bad_alloc();
        cursor_ = request_bytes - space + bytes;
        outstanding_.fetch_add(1, std::memory_order_relaxed);
        return p;
    }

    void drop() noexcept {
        if (outstanding_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // Keep the bytes leased until the header itself is gone.
            auto storage = std::move(block_);
            std::destroy_at(this);
        }
    }
};

static_assert(sizeof(RequestStorage) < request_bytes &&
              alignof(RequestStorage) <= memory::block_alignment);

template<class T>
struct RequestAllocator {
    using value_type = T;
    RequestStorage* storage;
    explicit RequestAllocator(RequestStorage* p) noexcept : storage(p) {}
    template<class U>
    RequestAllocator(const RequestAllocator<U>& a) noexcept : storage(a.storage) {}
    template<class U>
    bool operator==(const RequestAllocator<U>& other) const noexcept { return storage == other.storage; }
    T* allocate(std::size_t n) {
        if (n > request_bytes / sizeof(T)) throw std::bad_alloc();
        return static_cast<T*>(storage->allocate(n * sizeof(T), alignof(T)));
    }
    void deallocate(T*, std::size_t) noexcept { storage->drop(); }
};

inline std::expected<Completion, status> acquire_completion(const memory::Pool& pool) {
    auto block = pool.try_acquire(request_bytes);
    if (!block) return std::unexpected(block.error());
    auto* header = reinterpret_cast<RequestStorage*>(block->bytes().data());
    std::construct_at(header, std::move(*block));
    auto release = [](RequestStorage* p) { p->drop(); };
    const std::unique_ptr<RequestStorage, decltype(release)> pin(header, release);
    try {
        return Completion(std::allocator_arg, RequestAllocator<std::byte>(header));
    } catch (const std::bad_alloc&) {
        return std::unexpected(status::internal);
    }
}
}  // namespace axon::bulk::detail
