#pragma once

#include <cstddef>
#include <span>
#include <utility>

namespace axon::memory { class Pool; }
namespace axon::memory::detail {
struct Block;

// The counter lives in the slot. Copying a published frame needs neither
// a new control block nor a lookup in the pool.
class BlockRef {
    friend class axon::memory::Pool;
    Block* block_ = nullptr;
    Block* detach_last() noexcept;
    void retain() noexcept;
    void release() noexcept;
public:
    BlockRef() = default;
    explicit BlockRef(Block* block) noexcept : block_(block) {}
    BlockRef(const BlockRef& other) noexcept : block_(other.block_) {
        if (block_) retain();
    }
    BlockRef(BlockRef&& other) noexcept : block_(std::exchange(other.block_, nullptr)) {}
    BlockRef& operator=(BlockRef other) noexcept {
        std::swap(block_, other.block_);
        return *this;
    }
    ~BlockRef() { if (block_) release(); }
    [[nodiscard]] std::span<std::byte> bytes() const noexcept;
    [[nodiscard]] std::size_t capacity() const noexcept;
};
}  // namespace axon::memory::detail
