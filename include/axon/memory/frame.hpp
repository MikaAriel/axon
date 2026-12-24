#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace axon::bulk {

using Bytes = std::span<const std::byte>;
using Producer = std::function<void(std::span<std::byte>)>;

class Frame {
public:
    Frame() = default;
    explicit Frame(std::vector<std::byte>&& bytes);
    [[nodiscard]] Bytes bytes() const & noexcept;
    Bytes bytes() const && = delete;
private:
    struct Storage;
    std::shared_ptr<const Storage> data_;
    static Frame produce(std::size_t, bool shared, const Producer&);
    int descriptor() const noexcept;
    friend class Peer;
};

}  // namespace axon::bulk
