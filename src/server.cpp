#include <axon/net/server.hpp>
#include <axon/memory/budget.hpp>

#include "net/transport.hpp"

#include <sys/random.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>

namespace axon::bulk {
namespace {
using namespace std::chrono;
using Code = grpc::StatusCode;
using Rpc = grpc::ServerContext;
std::string nonce() {
    std::string token(detail::ticket_size, '\0');
    if (::getrandom(token.data(), token.size(), 0) != static_cast<ssize_t>(token.size()))
        throw std::runtime_error("could not issue a transfer token");
    return token;
}

struct Slot {
    memory::Reservation reservation;
    std::size_t size;
    clock::time_point deadline;
    detail::SharedView shared;
    std::vector<std::byte> received;
    Bytes bytes() const { return shared ? shared->bytes() : Bytes(received); }
};
}  // namespace

struct Server::State final : v1::Bulk::Service {
    Config config;
    Handler handler;
    v1::Capabilities caps;
    std::mutex lock;
    std::map<std::string, Slot, std::less<>> slots;
    std::size_t active = 0, active_bytes = 0;
    std::unique_ptr<detail::ShmListener> shm;
    std::unique_ptr<detail::RdmaListener> rdma;
    std::unique_ptr<grpc::Server> server;
    std::jthread reaper;
    std::unique_ptr<discovery::Announcer> announcement;

    State(Config cfg, Handler on_frame, const Credentials& tls)
        : config(std::move(cfg)), handler(std::move(on_frame)) {
        validate(config);
        if (config.queue_slots || config.request_slots)
            throw std::invalid_argument("queue_slots and request_slots are only valid for Peer");
        if (config.peer_cpu) throw std::invalid_argument("peer_cpu is only valid for Peer");
        if (!config.frame_pool.empty()) throw std::invalid_argument("frame_pool is only valid for Peer");
        if (config.target.empty()) throw std::invalid_argument("server requires an explicit bind target");
        if (!handler) throw std::invalid_argument("missing frame handler");
        auto endpoint = detail::address(config, tls, true);
        caps.set_generation(nonce());
        caps.set_max_bytes(config.max_bytes);
        caps.set_inline_bytes(config.inline_bytes);
        caps.set_require_extra(detail::strict(config.mode));
        if (config.transport == Transport::grpc_uds && config.mode != net::bulk_mode::inline_only) {
            shm = std::make_unique<detail::ShmListener>(config.target + ".shm",
                detail::ShmListener::Ticketed{},
                [this](std::string_view id, int fd) { return stage(id, fd, {}); });
            caps.set_extra(v1::SHM);
        } else if (config.rdma_port && detail::rdma_available()) {
            rdma = std::make_unique<detail::RdmaListener>(config.rdma_ipv4, config.rdma_port,
                [this](std::string_view id, std::vector<std::byte>&& data) {
                    return stage(id, -1, std::move(data));
                });
            caps.set_extra(v1::RDMA);
            caps.set_rdma_port(config.rdma_port);
        }
        if (caps.require_extra() && !shm && !rdma)
            throw std::runtime_error("required bulk transport unavailable");
        if (shm || rdma) reaper = std::jthread([this](std::stop_token stop) {
            std::condition_variable_any timer;
            std::unique_lock guard(lock);
            while (!stop.stop_requested()) {
                timer.wait_for(guard, stop, seconds(1), [] { return false; });
                expire();
            }
        });

        grpc::ServerBuilder builder;
        if (config.transport == Transport::grpc_uds) {
            builder.AddListeningPort(endpoint, grpc::experimental::LocalServerCredentials(UDS));
        } else {
            grpc::SslServerCredentialsOptions ssl(GRPC_SSL_REQUEST_AND_REQUIRE_CLIENT_CERTIFICATE_AND_VERIFY);
            ssl.pem_root_certs = tls.ca;
            ssl.pem_key_cert_pairs.push_back({tls.key, tls.certificate});
            builder.AddListeningPort(endpoint, grpc::SslServerCredentials(ssl));
        }
        builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
        builder.SetMaxReceiveMessageSize(static_cast<int>(config.inline_bytes) + detail::wire_overhead);
        builder.RegisterService(this);
        server = builder.BuildAndStart();
        if (!server) throw std::runtime_error("gRPC listen failed");
        if (config.discovery) {
            try {
                announcement = std::make_unique<discovery::Announcer>(*config.discovery, config.target);
            } catch (...) {
                server->Shutdown(system_clock::now() + seconds(2));
                throw;
            }
        }
    }

    ~State() override {
        announcement.reset();
        server->Shutdown(system_clock::now() + seconds(2));
    }

    void expire() {
        auto now = clock::now();
        std::erase_if(slots, [now](const auto& item) { return item.second.deadline <= now; });
    }
    bool fits(std::size_t size) {
        expire();
        auto used = active_bytes;
        for (const auto& [_, slot] : slots) used += slot.size;
        return active + slots.size() < detail::max_pending && size <= detail::pending_bytes - used;
    }

    clock::time_point deadline(Rpc* rpc) const {
        const auto limit = milliseconds(config.timeout_ms);
        const auto remaining = rpc->deadline() - system_clock::now();
        return clock::now() + std::min<clock::duration>(remaining, limit);
    }
    grpc::Status Hello(Rpc*, const v1::Empty*, v1::Capabilities* reply) override {
        *reply = caps;
        return grpc::Status::OK;
    }

    grpc::Status Reserve(Rpc* rpc, const v1::Reservation* r, v1::Ticket* reply) override {
        if (r->generation() != caps.generation() || r->path() == v1::INLINE ||
            r->path() != caps.extra() || !r->size() || r->size() > config.max_bytes)
            return {Code::FAILED_PRECONDITION, "invalid reservation"};
        const auto until = deadline(rpc);
        if (rpc->IsCancelled() || until <= clock::now())
            return {Code::DEADLINE_EXCEEDED, "expired reservation"};
        try {
            auto token = nonce();
            std::lock_guard guard(lock);
            if (!fits(r->size()))
                return {Code::RESOURCE_EXHAUSTED, "staging full"};
            const auto& budget = r->path() == v1::SHM ? config.shm_budget : config.managed_budget;
            memory::Reservation reservation;
            if (budget) {
                try { reservation = budget->reserve(r->size()); }
                catch (const std::bad_alloc&) { return {Code::RESOURCE_EXHAUSTED, "budget full"}; }
            }
            if (!slots.emplace(token, Slot{std::move(reservation), r->size(), until, {}, {}}).second)
                return {Code::INTERNAL, "duplicate token"};
            reply->set_token(std::move(token));
            return grpc::Status::OK;
        } catch (...) { return {Code::INTERNAL, "cannot reserve"}; }
    }

    bool stage(std::string_view id, int shared_fd, std::vector<std::byte> received) {
        std::lock_guard guard(lock);
        auto it = slots.find(id);
        if (it == slots.end()) return false;
        auto& slot = it->second;
        if (slot.deadline <= clock::now() || !slot.bytes().empty()) return false;
        if (shared_fd >= 0) {
            // Keep the reservation pinned through size validation and mmap.
            slot.shared = std::make_shared<detail::Mapping>(shared_fd, slot.size);
        } else {
            if (slot.size != received.size()) return false;
            slot.received = std::move(received);
        }
        return true;
    }

    grpc::Status Deliver(Rpc* rpc, const v1::Envelope* request, v1::Ack* ack) override {
        if (request->generation() != caps.generation())
            return {Code::FAILED_PRECONDITION, "stale connection"};
        // Extracting a ticket changes ownership, but its budget stays charged
        // until the application returns, including exception and deadline paths.
        struct Charge {
            State& state;
            std::size_t size = 0;
            ~Charge() {
                if (!size) return;
                std::lock_guard guard(state.lock);
                --state.active;
                state.active_bytes -= size;
            }
        } charge{*this};
        Bytes bytes;
        Slot owner{};
        std::unique_lock guard(lock);
        if (request->has_inline_data()) {
            if (caps.require_extra() || request->inline_data().empty() ||
                request->inline_data().size() > config.inline_bytes)
                return {Code::INVALID_ARGUMENT, "inline data disallowed"};
            bytes = std::as_bytes(std::span(request->inline_data()));
            if (!fits(bytes.size())) return {Code::RESOURCE_EXHAUSTED, "receiver full"};
            if (config.managed_budget) {
                try { owner.reservation = config.managed_budget->reserve(bytes.size()); }
                catch (const std::bad_alloc&) { return {Code::RESOURCE_EXHAUSTED, "budget full"}; }
            }
            ack->set_path(v1::INLINE);
        } else {
            auto entry = slots.extract(request->token());
            if (entry.empty() || entry.mapped().deadline <= clock::now() ||
                entry.mapped().bytes().empty())
                return {Code::FAILED_PRECONDITION, "invalid or expired transfer"};
            owner = std::move(entry.mapped());
            bytes = owner.bytes();
            ack->set_path(caps.extra());
        }
        ++active;
        active_bytes += bytes.size();
        charge.size = bytes.size();
        guard.unlock();
        auto until = deadline(rpc);
        if (owner.size) until = std::min(until, owner.deadline);
        if (rpc->IsCancelled() || until <= clock::now())
            return {Code::DEADLINE_EXCEEDED, "expired before dispatch"};
        try {
            ack->set_reply(handler({until}, bytes));
            ack->set_size(bytes.size());
            return grpc::Status::OK;
        } catch (...) { return {Code::INTERNAL, "handler failed"}; }
    }
};

Server::Server(Config cfg, Handler handler, const Credentials& tls)
    : state_(std::make_unique<State>(std::move(cfg), std::move(handler), tls)) {}
Server::~Server() = default;
}  // namespace axon::bulk
