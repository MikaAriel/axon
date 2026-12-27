#pragma once

#include "staging.hpp"

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace axon::bulk::detail {

// Borrows the descriptor only during construction. The last view unmaps it.
class Mapping {
public:
    explicit Mapping(int sealed_fd, std::size_t expected_bytes = 0);
    ~Mapping();
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept;

private:
    void* address_;
    std::size_t size_;
};

using SharedView = std::shared_ptr<const Mapping>;
// The handler must promptly validate the reservation and retain the view on
// success. The acknowledgement covers staging only, not application processing.
using ShmHandler = std::function<bool(std::string_view token, SharedView)>;

class ShmListener {
public:
    ShmListener(const std::string& path, ShmHandler handler);
    // A ticketed server first verifies the slot under its reservation lock,
    // then constructs Mapping(fd, slot.size) before this callback returns.
    struct Ticketed {};
    using DescriptorHandler = std::function<bool(std::string_view token, int borrowed_fd)>;
    ShmListener(const std::string& path, Ticketed, DescriptorHandler handler);
    ~ShmListener();

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Absolute socket path under a private directory, 32 opaque ticket bytes.
void send_shm(const std::string& path, std::string_view token,
              std::span<const std::byte> payload,
              std::chrono::steady_clock::time_point deadline, StagingSession* = nullptr);

// Borrows a memfd sealed against writes, growth, shrinkage and further seals.
void send_shm_fd(const std::string& path, std::string_view token, int sealed_fd,
                 std::chrono::steady_clock::time_point deadline, StagingSession* = nullptr);

}  // namespace axon::bulk::detail
