#include <axon/net/local.hpp>
#include <axon/task/thread.hpp>

#include "net/work_queue.hpp"

#include <algorithm>
#include <utility>

namespace axon::bulk {

struct LocalPeer::State {
    Config config;
    Handler handle;
    detail::WorkQueue<void> queue;
    std::atomic<bool> closed{false};

    State(Config cfg, Handler local)
        : config(std::move(cfg)), handle(std::move(local)), queue(config) {}

    result<void> submit(context ctx, Frame&& frame, Pending* pending) {
        ctx.deadline = std::min(ctx.deadline, clock::now() + std::chrono::milliseconds(config.timeout_ms));
        if (auto error = detail::interrupted(ctx)) return detail::reject(*error);
        if (closed) return detail::reject(status::closed);
        if (frame.bytes().empty() || frame.bytes().size() > config.max_bytes)
            return detail::reject(status::invalid);
        std::optional<detail::Completion> completion;
        if (pending && !queue.prepare_completion(completion, config))
            return detail::reject(status::busy);
        return queue.post(ctx, std::move(frame), net::route::view, pending, {}, std::move(completion));
    }

    void run() {
        queue.run([this](const auto& work) {
            return detail::dispatch_local(handle, work.ctx, work.frame.bytes());
        }, [](const auto&, failure) {});
    }
};

void local::validate(const Config& cfg) {
    detail::check_storage(cfg);
    detail::check_thread(cfg);
}

LocalPeer::LocalPeer(Config cfg, Handler handle) {
    local::validate(cfg);
    if (!handle) throw std::invalid_argument("missing local handler");
    state_ = std::make_shared<State>(std::move(cfg), std::move(handle));
    worker_ = task::start_thread([state = state_] { state->run(); }, state_->config.peer_cpu);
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
    Pending pending;
    auto submitted = state_->submit(ctx, std::move(frame), &pending);
    if (!submitted) return std::unexpected(submitted.error());
    return pending;
}
std::size_t LocalPeer::failed_sends() const noexcept { return state_->queue.failures.load(); }
TransferStats LocalPeer::diagnostics() const noexcept { return state_->queue.trace.snapshot(); }
bool LocalPeer::on_worker_thread() const noexcept { return worker_.get_id() == std::this_thread::get_id(); }
void LocalPeer::close() {
    state_->closed = true;
    state_->queue.inbox.close();
}
}  // namespace axon::bulk
