#pragma once

#include "config.hpp"
#include "types.hpp"

#include <cstddef>
#include <memory>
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
    [[nodiscard]] Frame prepare(std::size_t bytes, const Producer&) const;
    // Success consumes the handle. A rejected submission leaves it intact.
    [[nodiscard]] result<void> send(context, Frame&&);
    [[nodiscard]] result<Pending> ask(context, Frame&&);
    [[nodiscard]] std::size_t failed_sends() const noexcept;
    void close();
private:
    struct State;
    std::shared_ptr<State> state_;
    std::jthread worker_;
};

}  // namespace axon::bulk
