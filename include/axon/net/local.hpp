#pragma once

#include "config.hpp"
#include "types.hpp"
#include "../task/in_flight.hpp"

#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <utility>

namespace axon::bulk {

#ifndef AXON_HAS_LOCAL
// Also available when this header is included directly without CMake.
namespace local { void validate(const Config&); }
#endif

// In-process endpoint for axon::local. Uses only the thread subset of Config.
// A handler's byte view expires when the handler returns.
class LocalPeer {
public:
    explicit LocalPeer(Config, Handler);
    // Explicitly tagged to leave ordinary uint64_t handlers unambiguous.
    // A checked handler may report a rejection before calling user code.
    using TryHandler = std::function<result<std::uint64_t>(context, Bytes)>;
    LocalPeer(Config, std::in_place_type_t<TryHandler>, TryHandler);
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
    [[nodiscard]] result<Pending> ask_tracked(context, Frame&&, task::detail::InFlight);
    [[nodiscard]] std::size_t failed_sends() const noexcept;
    [[nodiscard]] TransferStats diagnostics() const noexcept;
    [[nodiscard]] task::RealtimeStats realtime_stats() const noexcept;
    [[nodiscard]] bool on_worker_thread() const noexcept;
    void close();
private:
    template<class F> void start(Config, F);
    struct State;
    std::shared_ptr<State> state_;
    std::jthread worker_;
};

}  // namespace axon::bulk
