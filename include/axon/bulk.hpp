#pragma once
#include <axon/config.hpp>

#include <functional>
#include <future>
#include <memory>
#include <span>
#include <thread>
#include <vector>

namespace axon::bulk {

struct Credentials {
    // PEM strings provided by the application. TCP requires mutual TLS.
    std::string ca, certificate, key;
};

using Bytes = std::span<const std::byte>;
using Producer = std::function<void(std::span<std::byte>)>;
// Input is borrowed only for this call. The network handler can run concurrently.
using Handler = std::function<std::uint64_t(context, Bytes)>;

struct Receipt {
    net::route path;
    std::size_t bytes;
    std::uint64_t reply;
};
using Pending = std::future<result<Receipt>>;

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

class Server {
public:
    Server(Config, Handler, const Credentials& = {});
    ~Server();
private:
    struct State;
    std::unique_ptr<State> state_;
};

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
