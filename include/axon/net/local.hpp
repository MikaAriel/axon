#pragma once

#include "config.hpp"
#include "types.hpp"

#include <expected>
#include <memory>
#include <optional>
#include <thread>

namespace axon::bulk {

// In-process endpoint for axon::local. Uses only the thread subset of Config.
// A handler's byte view expires when the handler returns.
class LocalPeer {
public:
    explicit LocalPeer(Config, Handler);
    ~LocalPeer();
    LocalPeer(const LocalPeer&) = delete;
    LocalPeer& operator=(const LocalPeer&) = delete;
    [[nodiscard]] net::route path_for(std::size_t) const noexcept;
    [[nodiscard]] std::expected<Frame, status> try_prepare(std::size_t, const Producer&) const;
    [[nodiscard]] Frame prepare(std::size_t, const Producer&) const;
    [[nodiscard]] std::optional<memory::PoolStats> frame_pool_stats() const;
    [[nodiscard]] std::optional<memory::PoolStats> request_pool_stats() const;
    // Success transfers ownership to the queue. Rejections preserve the frame.
    [[nodiscard]] result<void> send(context, Frame&&);
    [[nodiscard]] result<Pending> ask(context, Frame&&);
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
