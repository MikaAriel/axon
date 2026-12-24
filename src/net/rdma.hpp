#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace axon::bulk::detail {

// The caller must explicitly trust this isolated fabric. The stream is plaintext.
bool rdma_available() noexcept;
using RdmaHandler = std::function<bool(std::string_view token, std::vector<std::byte>&&)>;

class RdmaListener {
public:
    RdmaListener(const std::string& ipv4, std::uint16_t port, RdmaHandler);
    ~RdmaListener();
private:
    struct State;
    std::unique_ptr<State> state_;
};

void send_rdma(const std::string& ipv4, std::uint16_t port, std::string_view token,
               std::span<const std::byte> payload, std::chrono::steady_clock::time_point deadline);

}  // namespace axon::bulk::detail
