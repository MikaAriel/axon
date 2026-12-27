#pragma once

#include "staging.hpp"

#include <axon/memory/pool.hpp>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace axon::bulk::detail {

// The caller must explicitly trust this isolated fabric. The stream is plaintext.
bool rdma_available() noexcept;

// The handler must authorize the ticket and length before calling the
// synchronous reader. The reader fills the entire span or throws.
using RdmaDeadline = std::chrono::steady_clock::time_point;
using RdmaReader = std::function<void(std::span<std::byte>, RdmaDeadline)>;
using RdmaHandler = std::function<bool(std::string_view, std::size_t, const RdmaReader&)>;
using RdmaHeader = std::array<std::byte, 40>;
bool stage_rdma_frame(const RdmaHeader&, const RdmaHandler&, const RdmaReader&);

// Held from the authenticated Reserve until Deliver has finished. A fixed
// pool has already charged its slabs, so it never needs a per-ticket charge.
class RdmaPayload {
    memory::Reservation reservation_;
    std::optional<memory::Buffer> pooled_;
    std::vector<std::byte> fallback_;
    std::size_t size_{};
    bool ready_{};
public:
    [[nodiscard]] static std::expected<RdmaPayload, status> reserve(
        std::size_t size, const std::optional<memory::Pool>&,
        const std::shared_ptr<memory::MemoryBudget>&);
    bool receive(std::size_t length, RdmaDeadline deadline, const RdmaReader&);
    [[nodiscard]] Bytes bytes() noexcept;
};

class RdmaListener {
public:
    RdmaListener(const std::string& ipv4, std::uint16_t port, RdmaHandler);
    ~RdmaListener();
private:
    struct State;
    std::unique_ptr<State> state_;
};

void send_rdma(const std::string& ipv4, std::uint16_t port, std::string_view token,
               std::span<const std::byte> payload, std::chrono::steady_clock::time_point deadline,
               StagingSession* = nullptr);

}  // namespace axon::bulk::detail
