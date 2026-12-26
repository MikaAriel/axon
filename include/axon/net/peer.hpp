#pragma once

#include "config.hpp"
#include "types.hpp"
#include "../task/in_flight.hpp"

#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <thread>

namespace axon::bulk {

class Peer {
public:
    // Supply a handler only for an in-process thread. Static targets negotiate during construction.
    // Discovery uses a background monitor and does not wait for a server.
    explicit Peer(Config, Handler local = {}, const Credentials& = {});
    ~Peer();
    Peer(const Peer&) = delete;
    Peer& operator=(const Peer&) = delete;
    [[nodiscard]] bool wait_ready(context) const;
    [[nodiscard]] net::route path_for(std::size_t bytes) const noexcept;
    // Reports invalid requests, pool exhaustion (busy) and pool allocation failures
    // (internal). Producer exceptions and errors outside the pool propagate.
    [[nodiscard]] std::expected<Frame, status> try_prepare(std::size_t bytes, const Producer&) const;
    // Throws invalid_argument for invalid requests and bad_alloc for pool failures.
    [[nodiscard]] Frame prepare(std::size_t bytes, const Producer&) const;
    [[nodiscard]] std::optional<memory::PoolStats> frame_pool_stats() const;
    [[nodiscard]] std::optional<memory::PoolStats> request_pool_stats() const;
    // Success consumes the handle. A rejected submission leaves it intact.
    [[nodiscard]] result<void> send(context, Frame&&);
    [[nodiscard]] result<Pending> ask(context, Frame&&);
    [[nodiscard]] result<Pending> ask_tracked(context, Frame&&, task::detail::InFlight);
    [[nodiscard]] std::size_t failed_sends() const noexcept;
    [[nodiscard]] TransferStats diagnostics() const noexcept;
    [[nodiscard]] bool on_worker_thread() const noexcept;
    void close();
private:
    struct State;
    std::shared_ptr<State> state_;
    std::jthread worker_;
};

}  // namespace axon::bulk
