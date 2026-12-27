#pragma once

#include "block_ref.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <span>
#include <vector>

namespace axon { class Runtime; }
namespace axon::memory { class Buffer; class MemoryBudget; class Pool; }

namespace axon::bulk {

using Bytes = std::span<const std::byte>;
using Producer = std::function<void(std::span<std::byte>)>;

class Frame {
public:
    Frame() = default;
    explicit Frame(std::vector<std::byte>&& bytes);
    // Fill a nonempty Linux memfd synchronously. The writable view expires
    // when fill returns. Only the sealed frame can be exported.
    [[nodiscard]] static Frame sealed(std::size_t size, const Producer& fill);
    // Caller owns the CLOEXEC duplicate (>= 3). Throws for heap/empty frames.
    [[nodiscard]] int duplicate_fd() const;
    [[nodiscard]] Bytes bytes() const & noexcept;
    Bytes bytes() const && = delete;
private:
    struct Storage;
    struct Timings { std::uint64_t mapping{}, sealing{}; };
    struct Exhausted final : std::bad_alloc {};
    std::shared_ptr<const Storage> data_;
    memory::detail::BlockRef pooled_;
    static Frame produce(std::size_t, bool shared, const Producer&,
                         const std::shared_ptr<memory::MemoryBudget>& = {}, Timings* = nullptr);
    int descriptor() const noexcept;
    friend class Peer;
    friend class LocalPeer;
    friend class axon::Runtime;
    friend class memory::Buffer;
    friend class memory::Pool;
};

}  // namespace axon::bulk
