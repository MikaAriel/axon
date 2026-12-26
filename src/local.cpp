#include <axon/net/local.hpp>
#include <axon/task/thread.hpp>

#include "net/work_queue.hpp"

#include <algorithm>
#include <utility>
#include <variant>

namespace axon::bulk {

struct LocalPeer::State {
    Config config;
    std::variant<Handler, TryHandler> handle;
    detail::WorkQueue<void> queue;
    std::atomic<bool> closed{false};

    template<class F> State(Config cfg, F local)
        : config(std::move(cfg)), handle(std::move(local)), queue(config) {}

    result<void> submit(context ctx, Frame&& frame, Pending* pending,
                        task::detail::InFlight in_flight = {}) {
        ctx.deadline = std::min(ctx.deadline, clock::now() + std::chrono::milliseconds(config.timeout_ms));
        if (auto error = detail::interrupted(ctx)) {
            if (queue.realtime) queue.rt.record(*error);
            return detail::reject(*error);
        }
        if (closed) return detail::reject(status::closed);
        if (!queue.on_producer()) {
            ++queue.rt.wrong_producer;
            return detail::reject(status::invalid);
        }
        if (frame.bytes().empty() || frame.bytes().size() > config.max_bytes)
            return detail::reject(status::invalid);
        std::optional<detail::Completion> completion;
        if (pending && !queue.prepare_completion(completion, config))
            return detail::reject(status::busy);
        auto result = queue.post(ctx, std::move(frame), net::route::view, pending, {},
                                 std::move(completion), std::move(in_flight));
        if (!result && queue.realtime) queue.rt.record(result.error().reason);
        return result;
    }

    void run() {
        std::visit([this](const auto& callback) {
            queue.run([&callback](const auto& work) {
                return detail::dispatch_local(callback, work.ctx, work.frame.bytes());
            }, [](const auto&, failure) {});
        }, handle);
    }
};

void local::validate(const Config& cfg) {
    detail::check_storage(cfg);
    detail::check_thread(cfg);
    if (cfg.realtime) {
        task::validate_realtime(*cfg.realtime);
        if (!cfg.request_slots || cfg.frame_pool.empty() ||
            std::ranges::any_of(cfg.frame_pool, [](const auto& s) { return s.initial != s.limit; }))
            throw std::invalid_argument("realtime LocalPeer requires fixed frame and request pools");
    }
}

LocalPeer::LocalPeer(Config cfg, Handler handle) {
    start(std::move(cfg), std::move(handle));
}
LocalPeer::LocalPeer(Config cfg, std::in_place_type_t<TryHandler>, TryHandler handle) {
    start(std::move(cfg), std::move(handle));
}
template<class F> void LocalPeer::start(Config cfg, F handle) {
    local::validate(cfg);
    if (!handle) throw std::invalid_argument("missing local handler");
    state_ = std::make_shared<State>(std::move(cfg), std::move(handle));
    worker_ = task::start_thread([state = state_] { state->run(); }, state_->config.peer_cpu,
                                 state_->config.realtime);
}
LocalPeer::~LocalPeer() {
    close();
    // Callbacks may release the last endpoint. The worker still owns the state.
    if (on_worker_thread()) worker_.detach();
}
net::route LocalPeer::path_for(std::size_t bytes) const noexcept {
    return !state_->closed && bytes && bytes <= state_->config.max_bytes
        ? net::route::view : net::route::reject;
}
std::expected<Frame, status> LocalPeer::try_prepare(std::size_t bytes, const Producer& fill) const try {
    if (!fill || path_for(bytes) == net::route::reject) return std::unexpected(status::invalid);
    if (state_->queue.pool) return state_->queue.pool->try_frame(bytes, fill);
    return Frame::produce(bytes, false, fill, state_->config.managed_budget);
} catch (const Frame::Exhausted&) { return std::unexpected(status::busy); }
Frame LocalPeer::prepare(std::size_t bytes, const Producer& fill) const {
    auto frame = try_prepare(bytes, fill);
    if (frame) return std::move(*frame);
    if (frame.error() == status::invalid) throw std::invalid_argument("invalid frame request");
    throw std::bad_alloc{};
}
std::optional<memory::PoolStats> LocalPeer::frame_pool_stats() const {
    if (!state_->queue.pool) return std::nullopt;
    return state_->queue.pool->stats();
}
std::optional<memory::PoolStats> LocalPeer::request_pool_stats() const {
    if (!state_->queue.requests) return std::nullopt;
    return state_->queue.requests->stats();
}
result<void> LocalPeer::send(context ctx, Frame&& frame) {
    return state_->submit(ctx, std::move(frame), nullptr);
}
result<Pending> LocalPeer::ask(context ctx, Frame&& frame) {
    return ask_tracked(ctx, std::move(frame), {});
}
result<Pending> LocalPeer::ask_tracked(context ctx, Frame&& frame, task::detail::InFlight in_flight) {
    Pending pending;
    auto submitted = state_->submit(ctx, std::move(frame), &pending, std::move(in_flight));
    if (!submitted) return std::unexpected(submitted.error());
    return pending;
}
std::size_t LocalPeer::failed_sends() const noexcept { return state_->queue.failures.load(); }
TransferStats LocalPeer::diagnostics() const noexcept { return state_->queue.trace.snapshot(); }
task::RealtimeStats LocalPeer::realtime_stats() const noexcept {
    return state_->queue.rt.snapshot(state_->config);
}
bool LocalPeer::on_worker_thread() const noexcept { return worker_.get_id() == std::this_thread::get_id(); }
void LocalPeer::close() {
    state_->closed = true;
    state_->queue.close();
}
}  // namespace axon::bulk
