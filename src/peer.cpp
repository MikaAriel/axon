#include <axon/net/peer.hpp>
#include <axon/task.hpp>

#include "net/work_queue.hpp"
#include "net/transport.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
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

// Routing is immutable after negotiation. Only the owning dispatch worker
// touches a lane's staging connection, and only within this generation.
struct Link {
    Config config;
    std::vector<std::unique_ptr<v1::Bulk::Stub>> stubs;
    mutable std::atomic<bool> revoked{false};
    v1::Capabilities caps;
    std::unique_ptr<detail::StagingSession[]> sessions;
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
        const auto channels = config.rpc_channels.value_or(1);
        if (channels > 1) options.SetInt(GRPC_ARG_USE_LOCAL_SUBCHANNEL_POOL, 1);
        const auto deadline = clock::now() + milliseconds(config.timeout_ms);
        for (std::size_t i = 0; i < channels; ++i) {
            auto stub = v1::Bulk::NewStub(grpc::CreateCustomChannel(target, creds, options));
            v1::Capabilities hello;
            auto rpc = call({deadline, stop},
                [&](auto* ctx) { return stub->Hello(ctx, v1::Empty{}, &hello); });
            if (!rpc.ok()) throw std::runtime_error("AXON handshake failed: " + rpc.error_message());
            if (i == 0) caps = std::move(hello);
            else if (hello.generation() != caps.generation() || hello.max_bytes() != caps.max_bytes() ||
                     hello.inline_bytes() != caps.inline_bytes() || hello.extra() != caps.extra() ||
                     hello.reusable_staging() != caps.reusable_staging() ||
                     hello.require_extra() != caps.require_extra() || hello.rdma_port() != caps.rdma_port())
                throw std::runtime_error("server capabilities changed during channel setup");
            stubs.push_back(std::move(stub));
        }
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
        if (caps.reusable_staging() && (use_shm || use_rdma))
            sessions = std::make_unique<detail::StagingSession[]>(channels);
    }

    // Preflight predicts the path. Reserve must issue an actual single-use
    // ticket before side-channel traffic. Never switch paths after submission.
    route path(std::size_t size) const noexcept {
        if (!size || (config.max_inflight_bytes && size > *config.max_inflight_bytes)) return route::reject;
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
            [&](auto* ctx) { return stubs.front()->Hello(ctx, v1::Empty{}, &probe); });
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
    std::size_t next_lane = 0;
    bool closed = false;
    std::unique_ptr<discovery::Watcher> watcher;
    std::jthread monitor;

    State(Config cfg, Handler handler, const Credentials& tls)
        : config((validate(cfg), std::move(cfg))), local(std::move(handler)),
          queue(config) {
        if (!config.rdma_pool.empty()) throw std::invalid_argument("rdma_pool requires Server");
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
        if (active) active->revoked = true;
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
            if (active && !link) active->revoked = true;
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
                        task::detail::InFlight in_flight = {},
                        std::optional<std::uint64_t> key = {}) {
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
        const auto channels = config.rpc_channels.value_or(1);
        const auto lane = key ? *key % channels : next_lane;
        auto posted = queue.post(ctx, std::move(frame), selected, pending, active, std::move(completion),
                                 std::move(in_flight), lane, !key && channels > 1);
        if (!key && channels > 1) next_lane = (next_lane + 1) % channels;
        return posted;
    }

    result<Receipt> dispatch(const Work& work, std::size_t lane) {
        const auto& ctx = work.ctx;
        const auto& frame = work.frame;
        const auto selected = work.path;
        const auto& link = work.link;
        const auto& config = link->config;
        const auto& caps = link->caps;
        auto bytes = frame.bytes();
        if (local) return detail::dispatch_local(local, ctx, bytes);
        const auto& stub = link->stubs[lane];
        if (auto error = interrupted(ctx)) return reject(*error);
        if (link->revoked) return reject(status::unavailable);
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
                if (link->revoked) return reject(status::unavailable);
                state = delivery::uncertain;
                auto* session = link->sessions ? &link->sessions[lane] : nullptr;
                if (path == v1::RDMA) {
                    if (queue.tracing) ++queue.trace.rdma;
                    detail::send_rdma(config.rdma_ipv4, config.rdma_port, ticket.token(), bytes, ctx.deadline, session);
                } else if (frame.descriptor() >= 0) {
                    if (queue.tracing) ++queue.trace.shm_direct;
                    detail::send_shm_fd(config.target + ".shm", ticket.token(), frame.descriptor(), ctx.deadline, session);
                } else {
                    detail::send_shm(config.target + ".shm", ticket.token(), bytes, ctx.deadline, session);
                    if (queue.tracing) {
                        ++queue.trace.shm_copied;
                        queue.trace.copy_bytes += bytes.size();
                    }
                }
                envelope.set_token(ticket.token());
            }
            if (auto error = interrupted(ctx)) return reject(*error, state);
            if (link->revoked) return reject(status::unavailable, state);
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

    void run(std::size_t lane) {
        queue.run([this, lane](const Work& work) {
            auto result = dispatch(work, lane);
            if (!result && work.link->sessions) work.link->sessions[lane].reset();
            return result;
        },
                  [this](const Work& work, failure error) {
            if (error.reason == status::unavailable && config.target.empty()) {
                std::unique_lock guard(mutex);
                if (active == work.link) invalidate(std::move(guard));
            }
        }, lane);
    }
};

Peer::Peer(Config cfg, Handler handler, const Credentials& tls)
    : state_(std::make_shared<State>(std::move(cfg), std::move(handler), tls)) {
    const auto n = state_->config.rpc_channels.value_or(1);
    try {
        workers_.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            workers_.push_back(task::start_thread([state = state_, i] { state->run(i); },
                                                  state_->config.peer_cpu));
    } catch (...) {
        state_->close(); // Wake any workers created before a partial start failure.
        throw;
    }
}
Peer::~Peer() {
    close();
    // A local callback may release the last Peer. The worker's shared state
    // remains alive until it drains the closed inbox and exits.
    for (auto& worker : workers_)
        if (worker.get_id() == std::this_thread::get_id()) worker.detach();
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
std::expected<Frame, status> Peer::copy_body(Bytes prefix, Bytes body) const {
    if (prefix.size() > SIZE_MAX - body.size()) return std::unexpected(status::invalid);
    const auto size = prefix.size() + body.size();
    if (state_->queue.pool) {
        const auto path = path_for(size);
        if (path == route::reject) return std::unexpected(status::invalid);
        if (path != route::shared) return state_->queue.pool->copy_body(prefix, body);
    }
    return try_prepare(size, [&](auto out) {
        if (!prefix.empty()) std::memcpy(out.data(), prefix.data(), prefix.size());
        if (!body.empty()) std::memcpy(out.data() + prefix.size(), body.data(), body.size());
    });
}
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
result<Pending> Peer::ask_ordered(context ctx, std::uint64_t key, Frame&& frame) {
    Pending pending;
    auto submitted = state_->submit(ctx, std::move(frame), &pending, {}, key);
    if (!submitted) return std::unexpected(submitted.error());
    return pending;
}
result<Pending> Peer::ask_tracked(context ctx, Frame&& frame, task::detail::InFlight in_flight) {
    Pending pending;
    auto submitted = state_->submit(ctx, std::move(frame), &pending, std::move(in_flight));
    if (!submitted) return std::unexpected(submitted.error());
    return pending;
}
std::size_t Peer::failed_sends() const noexcept { return state_->queue.failures.load(); }
TransferStats Peer::diagnostics() const noexcept { return state_->queue.trace.snapshot(); }
bool Peer::on_worker_thread() const noexcept {
    return std::ranges::any_of(workers_, [](const auto& w) { return w.get_id() == std::this_thread::get_id(); });
}
void Peer::close() { state_->close(); }
}  // namespace axon::bulk
