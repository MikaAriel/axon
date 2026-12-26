#include <axon/net/peer.hpp>
#include <axon/task.hpp>

#include "net/work_queue.hpp"
#include "net/transport.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

namespace axon::bulk {
namespace {
using namespace std::chrono;
using net::route;
using net::sharing;
using detail::Completion;
using detail::interrupted;
using detail::reject;
status reason(const grpc::Status& rpc) {
    switch (rpc.error_code()) {
        case grpc::StatusCode::DEADLINE_EXCEEDED: return status::expired;
        case grpc::StatusCode::CANCELLED: return status::cancelled;
        case grpc::StatusCode::RESOURCE_EXHAUSTED: return status::busy;
        case grpc::StatusCode::INVALID_ARGUMENT: return status::invalid;
        case grpc::StatusCode::PERMISSION_DENIED:
        case grpc::StatusCode::UNAUTHENTICATED: return status::denied;
        case grpc::StatusCode::INTERNAL: return status::internal;
        default: return status::unavailable;
    }
}

template<class Invoke>
grpc::Status call(context ctx, Invoke invoke) {
    grpc::ClientContext rpc;
    rpc.set_deadline(system_clock::now() + (ctx.deadline - clock::now()));
    std::stop_callback cancel(ctx.stop, [&] { rpc.TryCancel(); });
    return invoke(&rpc);
}

// Immutable after negotiation. Work accepted before a change never switches
// destinations while queued or in flight.
struct Link {
    Config config;
    std::unique_ptr<v1::Bulk::Stub> stub;
    v1::Capabilities caps;
    bool use_shm = false, use_rdma = false;
    Link(Config cfg, const Credentials& tls, std::stop_token stop = {}, bool discovered = false)
        : config(std::move(cfg)) {
        validate(config);
        if (config.transport == Transport::thread) return;
        auto target = detail::address(config, tls, false);
        grpc::ChannelArguments options;
        options.SetInt(GRPC_ARG_ENABLE_RETRIES, 0);
        // Verify the configured identity independently of the untrusted SRV/A
        // response. No certificate name or credentials come from DNS.
        if (discovered) options.SetSslTargetNameOverride(config.discovery->name + ".local");
        options.SetMaxSendMessageSize(static_cast<int>(config.inline_bytes) + detail::wire_overhead);
        options.SetMaxReceiveMessageSize(detail::wire_overhead);
        const bool uds = config.transport == Transport::grpc_uds;
        auto creds = uds ? grpc::experimental::LocalCredentials(UDS)
                         : grpc::SslCredentials({tls.ca, tls.key, tls.certificate});
        stub = v1::Bulk::NewStub(grpc::CreateCustomChannel(target, creds, options));
        auto rpc = call({clock::now() + milliseconds(config.timeout_ms), stop},
            [&](auto* ctx) { return stub->Hello(ctx, v1::Empty{}, &caps); });
        if (!rpc.ok()) throw std::runtime_error("AXON handshake failed: " + rpc.error_message());
        if (caps.generation().size() != detail::ticket_size || !caps.max_bytes() ||
            !caps.inline_bytes() || caps.inline_bytes() > caps.max_bytes() ||
            !v1::Path_IsValid(caps.extra()) || (uds && caps.extra() == v1::RDMA) ||
            (!uds && caps.extra() == v1::SHM))
            throw std::runtime_error("invalid peer capabilities");
        config.max_bytes = std::min<std::size_t>(config.max_bytes, caps.max_bytes());
        config.inline_bytes = std::min<std::size_t>(config.inline_bytes, caps.inline_bytes());
        use_shm = uds && caps.extra() == v1::SHM;
        use_rdma = !uds && caps.extra() == v1::RDMA && config.rdma_port &&
                   config.rdma_port == caps.rdma_port() && detail::rdma_available();
        if ((config.mode == net::bulk_mode::require_shm && !use_shm) ||
            (config.mode == net::bulk_mode::require_rdma && !use_rdma) ||
            (caps.require_extra() && (!detail::strict(config.mode) || (!use_shm && !use_rdma))))
            throw std::runtime_error("required transport was not negotiated");
    }

    // Preflight predicts the path. Reserve must issue an actual single-use
    // ticket before side-channel traffic. Never switch paths after submission.
    route path(std::size_t size) const noexcept {
        if (!size) return route::reject;
        const auto peer = config.transport == Transport::thread ? net::endpoint::in_process :
            config.transport == Transport::grpc_uds ? net::endpoint::private_uds : net::endpoint::remote;
        return net::select_bulk(
            {peer, true, use_shm ? sharing::leased : sharing::unavailable,
             !caps.require_extra() && size <= config.inline_bytes},
            {config.mode, config.crossover_bytes, config.max_bytes},
            {size, use_rdma ? sharing::leased : sharing::unavailable, false});
    }

    bool alive(std::stop_token stop) const {
        v1::Capabilities probe;
        auto rpc = call({clock::now() + milliseconds(config.timeout_ms), stop},
            [&](auto* ctx) { return stub->Hello(ctx, v1::Empty{}, &probe); });
        return rpc.ok() && probe.generation() == caps.generation();
    }
};
using Queue = detail::WorkQueue<Link>;
using Work = Queue::Work;
}  // namespace

std::size_t detail::queue_storage_bytes(std::size_t slots) {
    return Queue::bytes(slots);
}

struct Peer::State {
    Config config;
    Handler local;
    Queue queue;
    std::mutex mutex;
    std::condition_variable_any changed;
    std::shared_ptr<const Link> active;
    std::optional<std::string> candidate;
    std::stop_source probe;
    std::uint64_t revision = 0;
    bool closed = false;
    std::unique_ptr<discovery::Watcher> watcher;
    std::jthread monitor;

    State(Config cfg, Handler handler, const Credentials& tls)
        : config((validate(cfg), std::move(cfg))), local(std::move(handler)),
          queue(config) {
        // Reject a misplaced CPU before opening connections or browsing DNS.
        // The dispatch worker verifies its own inherited mask again at startup.
        if (config.peer_cpu) task::detail::current_mask(config.peer_cpu);
        if (static_cast<bool>(local) != (config.transport == Transport::thread))
            throw std::invalid_argument("supply a local handler only for thread transport");
        config.local_frame_pool = false;
        config.frame_pool.clear();  // Keep pool metadata out of subsequent Link copies.
        if (!config.target.empty()) {
            active = std::make_shared<Link>(config, tls);
            return;
        }
        if (tls.ca.empty() || tls.certificate.empty() || tls.key.empty())
            throw std::invalid_argument("mDNS requires mutual TLS");
        watcher = std::make_unique<discovery::Watcher>(*config.discovery,
            [this](std::optional<std::string> target) {
                std::unique_lock guard(mutex);
                if (closed || target == candidate) return;
                candidate = std::move(target);
                invalidate(std::move(guard));
            });
        monitor = std::jthread([this, tls](std::stop_token stop) { follow(tls, stop); });
    }

    void invalidate(std::unique_lock<std::mutex> guard) {
        ++revision;
        active.reset();
        auto previous = probe;
        guard.unlock();
        previous.request_stop();
        changed.notify_all();
    }

    // Keep network I/O out of the discovery callback and the dispatch queue.
    // A failed handshake probes only Hello. No application message is retried.
    void follow(const Credentials& tls, std::stop_token stop) {
        std::unique_lock guard(mutex);
        auto delay = 100ms;
        while (!stop.stop_requested() && !closed) {
            changed.wait(guard, stop, [&] { return closed || candidate.has_value(); });
            if (stop.stop_requested() || closed) break;
            const auto version = revision;
            auto cfg = config;
            cfg.target = *candidate;
            auto link = active;
            probe = std::stop_source{};
            auto token = probe.get_token();
            std::stop_callback shutdown(stop, [source = probe] { source.request_stop(); });
            guard.unlock();
            try {
                if (link && !link->alive(token)) link.reset();
                else if (!link) link = std::make_shared<Link>(std::move(cfg), tls, token, true);
            } catch (const std::exception&) { link.reset(); }
            guard.lock();
            if (version != revision) { delay = 100ms; continue; }
            if (closed || stop.stop_requested()) break;
            active = std::move(link);
            changed.notify_all();
            auto pause = active ? 5000ms : delay;
            delay = active ? 100ms : std::min(delay * 2, 2000ms);
            if (changed.wait_for(guard, stop, pause, [&] { return closed || version != revision; }))
                delay = 100ms;
        }
    }

    void close() {
        {
            std::lock_guard guard(mutex);
            if (closed) return;
            closed = true;
            active.reset();
        }
        queue.close();
        changed.notify_all();
        monitor.request_stop();
        watcher.reset();
    }

    result<void> submit(context ctx, Frame&& frame, Pending* pending,
                        task::detail::InFlight in_flight = {}) {
        ctx.deadline = std::min(ctx.deadline, clock::now() + milliseconds(config.timeout_ms));
        if (auto error = interrupted(ctx)) return reject(*error);
        const auto bytes = frame.bytes().size();
        std::optional<Completion> completion;
        if (pending && !queue.prepare_completion(completion, config))
            return detail::reject(status::busy);
        std::lock_guard guard(mutex);
        if (closed) return reject(status::closed);
        if (!active) return reject(status::unavailable);
        const auto selected = active->path(bytes);
        if (selected == route::reject) return reject(status::invalid);
        return queue.post(ctx, std::move(frame), selected, pending, active, std::move(completion),
                          std::move(in_flight));
    }

    result<Receipt> dispatch(const Work& work) {
        const auto& ctx = work.ctx;
        const auto& frame = work.frame;
        const auto selected = work.path;
        const auto& link = work.link;
        const auto& config = link->config;
        const auto& stub = link->stub;
        const auto& caps = link->caps;
        auto bytes = frame.bytes();
        if (local) return detail::dispatch_local(local, ctx, bytes);
        if (auto error = interrupted(ctx)) return reject(*error);
        delivery state = delivery::not_sent;
        try {
            v1::Envelope envelope;
            envelope.set_generation(caps.generation());
            const auto path = selected == route::shared ? v1::SHM :
                              selected == route::rdma ? v1::RDMA : v1::INLINE;
            memory::Reservation staging;
            if (path == v1::INLINE) {
                envelope.set_inline_data(bytes.data(), bytes.size());
                if (queue.tracing) {
                    if (selected == route::inline_uds) ++queue.trace.inline_uds;
                    else ++queue.trace.inline_rpc;
                    queue.trace.copy_bytes += bytes.size();
                }
            } else {
                // Copying an existing heap frame to a new memfd also consumes
                // the sender's SHM allowance until transfer has completed.
                if (path == v1::SHM && frame.descriptor() < 0 && config.shm_budget) {
                    try { staging = config.shm_budget->reserve(bytes.size()); }
                    catch (const std::bad_alloc&) { return reject(status::busy); }
                }
                v1::Reservation reserve;
                reserve.set_generation(caps.generation());
                reserve.set_path(path);
                reserve.set_size(bytes.size());
                v1::Ticket ticket;
                auto rpc = call(ctx, [&](auto* c) { return stub->Reserve(c, reserve, &ticket); });
                if (!rpc.ok()) return reject(reason(rpc));
                if (ticket.token().size() != detail::ticket_size) return reject(status::invalid);
                if (auto error = interrupted(ctx)) return reject(*error);
                state = delivery::uncertain;
                if (path == v1::RDMA) {
                    if (queue.tracing) ++queue.trace.rdma;
                    detail::send_rdma(config.rdma_ipv4, config.rdma_port, ticket.token(), bytes, ctx.deadline);
                } else if (frame.descriptor() >= 0) {
                    if (queue.tracing) ++queue.trace.shm_direct;
                    detail::send_shm_fd(config.target + ".shm", ticket.token(), frame.descriptor(), ctx.deadline);
                } else {
                    detail::send_shm(config.target + ".shm", ticket.token(), bytes, ctx.deadline);
                    if (queue.tracing) {
                        ++queue.trace.shm_copied;
                        queue.trace.copy_bytes += bytes.size();
                    }
                }
                envelope.set_token(ticket.token());
            }
            if (auto error = interrupted(ctx)) return reject(*error, state);
            v1::Ack ack;
            state = delivery::uncertain;
            auto rpc = call(ctx, [&](auto* c) { return stub->Deliver(c, envelope, &ack); });
            if (!rpc.ok()) return reject(reason(rpc), state);
            if (ack.path() != path || ack.size() != bytes.size()) return reject(status::invalid, state);
            return Receipt{selected, ack.size(), ack.reply()};
        } catch (...) {
            return reject(interrupted(ctx).value_or(status::unavailable), state);
        }
    }

    void run() {
        queue.run([this](const Work& work) { return dispatch(work); },
                  [this](const Work& work, failure error) {
            if (error.reason == status::unavailable && config.target.empty()) {
                std::unique_lock guard(mutex);
                if (active == work.link) invalidate(std::move(guard));
            }
        });
    }
};

Peer::Peer(Config cfg, Handler handler, const Credentials& tls)
    : state_(std::make_shared<State>(std::move(cfg), std::move(handler), tls)),
      worker_(task::start_thread([state = state_] { state->run(); }, state_->config.peer_cpu)) {}
Peer::~Peer() {
    close();
    // A local callback may release the last Peer. The worker's shared state
    // remains alive until it drains the closed inbox and exits.
    if (worker_.get_id() == std::this_thread::get_id()) worker_.detach();
}
bool Peer::wait_ready(context ctx) const {
    std::unique_lock guard(state_->mutex);
    state_->changed.wait_until(guard, ctx.stop, ctx.deadline,
        [&] { return state_->closed || state_->active; });
    return !interrupted(ctx) && !state_->closed && state_->active;
}
net::route Peer::path_for(std::size_t size) const noexcept {
    std::lock_guard guard(state_->mutex);
    return state_->active ? state_->active->path(size) : route::reject;
}
std::expected<Frame, status> Peer::try_prepare(std::size_t size, const Producer& fill) const try {
    const auto path = path_for(size);
    if (!fill || path == net::route::reject) return std::unexpected(status::invalid);
    if (state_->queue.pool && path != net::route::shared) return state_->queue.pool->try_frame(size, fill);
    const bool shared = path == net::route::shared;
    const bool trace = shared && state_->queue.tracing;
    const auto start = trace ? clock::now() : clock::time_point{};
    Frame::Timings timings;
    auto frame = Frame::produce(size, shared, fill,
        shared ? state_->config.shm_budget : state_->config.managed_budget, trace ? &timings : nullptr);
    if (trace) {
        ++state_->queue.trace.prepared_shm;
        state_->queue.trace.shm_mapping_ns += timings.mapping;
        state_->queue.trace.shm_seal_ns += timings.sealing;
        state_->queue.trace.shm_prepare_ns += detail::TransferTrace::elapsed(start);
    }
    return frame;
} catch (const Frame::Exhausted&) { return std::unexpected(status::busy); }
Frame Peer::prepare(std::size_t size, const Producer& fill) const {
    auto frame = try_prepare(size, fill);
    if (frame) return std::move(*frame);
    if (frame.error() == status::invalid) throw std::invalid_argument("invalid frame request");
    throw std::bad_alloc{};
}
std::optional<memory::PoolStats> Peer::frame_pool_stats() const {
    if (!state_->queue.pool) return std::nullopt;
    return state_->queue.pool->stats();
}
std::optional<memory::PoolStats> Peer::request_pool_stats() const {
    if (!state_->queue.requests) return std::nullopt;
    return state_->queue.requests->stats();
}
result<void> Peer::send(context ctx, Frame&& frame) {
    return state_->submit(ctx, std::move(frame), nullptr);
}
result<Pending> Peer::ask(context ctx, Frame&& frame) {
    return ask_tracked(ctx, std::move(frame), {});
}
result<Pending> Peer::ask_tracked(context ctx, Frame&& frame, task::detail::InFlight in_flight) {
    Pending pending;
    auto submitted = state_->submit(ctx, std::move(frame), &pending, std::move(in_flight));
    if (!submitted) return std::unexpected(submitted.error());
    return pending;
}
std::size_t Peer::failed_sends() const noexcept { return state_->queue.failures.load(); }
TransferStats Peer::diagnostics() const noexcept { return state_->queue.trace.snapshot(); }
bool Peer::on_worker_thread() const noexcept { return worker_.get_id() == std::this_thread::get_id(); }
void Peer::close() { state_->close(); }
}  // namespace axon::bulk
