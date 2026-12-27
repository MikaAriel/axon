#include "net/rdma.hpp"
#include "net/constraints.hpp"

#include <arpa/inet.h>
#include <cstring>
#include <stdexcept>
#include <utility>

#ifdef AXON_WITH_RDMA
#include <rdma/rsocket.h>
#include <fcntl.h>
#include <sys/timerfd.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <system_error>
#include <thread>
#include <type_traits>
#endif

namespace axon::bulk::detail {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr std::size_t max_bytes = 32 * 1024 * 1024;
constexpr std::size_t ticket_size = 32;
static_assert(RdmaHeader{}.size() == 8 + ticket_size);

sockaddr_in endpoint(const std::string& ipv4, std::uint16_t port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (!port || ipv4.contains('\0') || inet_pton(AF_INET, ipv4.c_str(), &addr.sin_addr) != 1)
        throw std::invalid_argument("RDMA requires numeric IPv4 and a port");
    const auto first = ntohl(addr.sin_addr.s_addr) >> 24;
    if (first == 0 || first == 127 || first >= 224)
        throw std::invalid_argument("RDMA requires a unicast fabric address");
    return addr;
}

#ifdef AXON_WITH_RDMA
[[noreturn]] void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

struct Stream {
    int fd;
    explicit Stream(int handle = rsocket(AF_INET, SOCK_STREAM, 0)) : fd(handle) {
        if (fd < 0) fail("RDMA stream");
        if (rfcntl(fd, F_SETFL, O_NONBLOCK) < 0) {
            const int error = errno;
            rclose(fd);
            throw std::system_error(error, std::generic_category(), "RDMA nonblocking");
        }
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    ~Stream() { if (fd >= 0) rclose(fd); }
};

// In rdma-core 50, a positive rpoll timeout can leave later polls stuck
// inside the library. Poll a real descriptor alongside the rsocket instead.
// One timer covers the whole frame, including any wait for its acknowledgment.
struct PollTimer {
    const int fd = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);

    explicit PollTimer(Clock::time_point deadline) {
        if (fd < 0) fail("RDMA timer");
        try { reset(deadline); }
        catch (...) { ::close(fd); throw; }
    }
    void reset(Clock::time_point deadline) {
        const auto remaining = deadline - Clock::now();
        if (remaining <= Clock::duration::zero())
            throw std::runtime_error("RDMA deadline expired");
        const auto secs = std::chrono::duration_cast<std::chrono::seconds>(remaining);
        const auto ns = std::chrono::ceil<std::chrono::nanoseconds>(remaining - secs);
        const itimerspec timeout{{}, {secs.count(), ns.count()}};
        if (timerfd_settime(fd, 0, &timeout, nullptr) < 0) fail("RDMA deadline");
    }
    PollTimer(const PollTimer&) = delete;
    PollTimer& operator=(const PollTimer&) = delete;
    ~PollTimer() { ::close(fd); }

    void wake() const noexcept {
        const itimerspec now{{}, {0, 1}};
        timerfd_settime(fd, 0, &now, nullptr);
    }
};

struct Transfer {
    int fd;
    Clock::time_point deadline;
    std::stop_token stop{};
    PollTimer timer{deadline};

    void check() const {
        if (stop.stop_requested() || Clock::now() >= deadline)
            throw std::runtime_error("RDMA transfer stopped or expired");
    }
    void wait(short events) const {
        std::stop_callback wake(stop, [this] { timer.wake(); });
        for (;;) {
            check();
            pollfd items[]{{fd, events, 0}, {timer.fd, POLLIN, 0}};
            const int rc = rpoll(items, 2, -1);
            if (rc < 0 && errno == EINTR) continue;
            if (rc < 0) fail("rpoll");
            if (items[1].revents) throw std::runtime_error("RDMA transfer stopped or expired");
            if (items[0].revents & events) return;
            throw std::runtime_error("RDMA peer disconnected");
        }
    }

    template<class Byte>
    void transfer(std::span<Byte> data) const {
        while (!data.empty()) {
            check();
            ssize_t n;
            if constexpr (std::is_const_v<Byte>)
                n = rsend(fd, data.data(), data.size(), MSG_DONTWAIT);
            else
                n = rrecv(fd, data.data(), data.size(), MSG_DONTWAIT);
            if (n > 0) data = data.subspan(static_cast<std::size_t>(n));
            else if (n == 0) throw std::runtime_error("truncated RDMA frame");
            else if (errno == EAGAIN || errno == EWOULDBLOCK)
                wait(std::is_const_v<Byte> ? POLLOUT : POLLIN);
            else if (errno != EINTR) fail("RDMA transfer");
        }
    }
    void write(std::span<const std::byte> bytes) const { transfer(bytes); }
    void read(std::span<std::byte> bytes) const { transfer(bytes); }
};

// Each reservation still carries AXR1 | big-endian length | binary ticket |
// data. Only a complete, successfully acknowledged frame permits reuse.
bool receive_frame(Transfer&& stream, const RdmaHandler& handler, RdmaHeader& header, std::size_t prefix) {
    stream.read(std::span(header).subspan(prefix));
    const bool accepted = stage_rdma_frame(header, handler, [&](auto out, auto until) {
        if (until < stream.deadline) {
            stream.deadline = until;
            stream.timer.reset(until);
        }
        stream.read(out);
        stream.check();
    });
    const std::byte ack{static_cast<unsigned char>(accepted)};
    stream.write({&ack, 1});
    return accepted;
}
#endif
}  // namespace

bool stage_rdma_frame(const RdmaHeader& header, const RdmaHandler& handler, const RdmaReader& read) {
    std::uint32_t length;
    std::memcpy(&length, header.data() + 4, sizeof(length));
    length = ntohl(length);
    if (std::memcmp(header.data(), "AXR1", 4) || !length || length > max_bytes) return false;
    const std::string_view ticket(reinterpret_cast<const char*>(header.data() + 8), ticket_size);
    bool started = false, complete = false;
    const bool accepted = handler(ticket, length, [&](auto bytes, auto deadline) {
        if (started || bytes.size() != length)
            throw std::runtime_error("invalid RDMA payload read");
        started = true;
        read(bytes, deadline);
        complete = true;
    });
    return accepted && complete;
}

std::expected<RdmaPayload, status> RdmaPayload::reserve(
    std::size_t size, const std::optional<memory::Pool>& pool,
    const std::shared_ptr<memory::MemoryBudget>& budget) {
    if (!size || size > max_bytes) return std::unexpected(status::invalid);
    RdmaPayload payload;
    if (pool) {
        auto buffer = pool->try_acquire(size);
        if (!buffer) return std::unexpected(buffer.error());
        payload.pooled_.emplace(std::move(*buffer));
    } else if (budget) {
        try { payload.reservation_ = budget->reserve(size); }
        catch (const std::bad_alloc&) { return std::unexpected(status::busy); }
    }
    payload.size_ = size;
    return payload;
}

bool RdmaPayload::receive(std::size_t length, RdmaDeadline deadline, const RdmaReader& read) {
    if (ready_ || !length || length != size_ || Clock::now() >= deadline) return false;
    if (!pooled_) fallback_.resize(size_);
    read(pooled_ ? pooled_->bytes() : std::span(fallback_), deadline);
    ready_ = Clock::now() < deadline;
    return ready_;
}

Bytes RdmaPayload::bytes() noexcept {
    if (!ready_) return {};
    return pooled_ ? Bytes(pooled_->bytes()) : Bytes(fallback_);
}

#ifdef AXON_WITH_RDMA
bool rdma_available() noexcept {
    int count = 0;
    std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)> devices(
        ibv_get_device_list(&count), ibv_free_device_list);
    if (!devices) return false;
    for (int i = 0; i < count; ++i) {
        std::unique_ptr<ibv_context, decltype(&ibv_close_device)> context(
            ibv_open_device(devices.get()[i]), ibv_close_device);
        ibv_device_attr device{};
        if (!context || ibv_query_device(context.get(), &device)) continue;
        for (int p = 1; p <= device.phys_port_cnt; ++p) {
            ibv_port_attr port{};
            if (!ibv_query_port(context.get(), p, &port) && port.state == IBV_PORT_ACTIVE)
                return true;
        }
    }
    return false;
}

struct RdmaListener::State {
    Stream listener;
    std::jthread worker;

    State(const sockaddr_in& addr, RdmaHandler handler) {
        if (rbind(listener.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0 ||
            rlisten(listener.fd, 8) < 0)
            fail("RDMA listen");
        worker = std::jthread([this, handler = std::move(handler)](std::stop_token stop) {
            // A listening rsocket can queue an accept without waking rpoll.
            // Check its nonblocking accept queue directly with bounded backoff.
            // Keep a fixed number of idle streams. Waiting for a header on a
            // reusable connection must not block acceptance of another lane.
            std::array<std::optional<Stream>, max_channels> peers;
            std::array<Clock::time_point, max_channels> expires{};
            auto pause = 10us;
            Clock::time_point resume{};
            while (!stop.stop_requested()) {
                bool progress = false;
                auto free = peers.size();
                for (std::size_t i = 0; i < peers.size() && !stop.stop_requested(); ++i) {
                    auto& peer = peers[i];
                    if (!peer) { free = i; continue; }
                    RdmaHeader header{};
                    const auto n = rrecv(peer->fd, header.data(), header.size(), MSG_DONTWAIT);
                    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
                        && Clock::now() < expires[i]) continue;
                    progress = true;
                    try {
                        if (n > 0 && receive_frame({peer->fd, Clock::now() + 5s, stop}, handler,
                                                   header, static_cast<std::size_t>(n))) {
                            expires[i] = Clock::now() + StagingSession::idle;
                            continue;
                        }
                    } catch (...) { /* A failed frame poisons only this stream. */ }
                    peer.reset();
                    free = i;
                }
                if (free < peers.size() && Clock::now() >= resume && !stop.stop_requested()) {
                    const int fd = raccept(listener.fd, nullptr, nullptr);
                    if (fd < 0) {
                        const auto error = accept_error(errno);
                        if (error == AcceptError::fatal) break;
                        if (error == AcceptError::backoff) resume = Clock::now() + 10ms;
                    } else {
                        try {
                            peers[free].emplace(fd);
                            expires[free] = Clock::now() + 5s;
                            progress = true;
                        } catch (...) { /* Stream construction closes the descriptor. */ }
                    }
                }
                if (progress) pause = 10us;
                else {
                    std::this_thread::sleep_for(pause);
                    pause = std::min(pause * 2, 250us);
                }
            }
        });
    }
};
#else
bool rdma_available() noexcept { return false; }
struct RdmaListener::State {};
#endif

RdmaListener::RdmaListener(const std::string& ipv4, std::uint16_t port, RdmaHandler handler) {
    const auto addr = endpoint(ipv4, port);
    if (!handler) throw std::invalid_argument("missing RDMA handler");
    if (!rdma_available()) throw std::runtime_error("no active RDMA port");
#ifdef AXON_WITH_RDMA
    state_ = std::make_unique<State>(addr, std::move(handler));
#else
    (void)addr;
#endif
}
RdmaListener::~RdmaListener() = default;

void send_rdma(const std::string& ipv4, std::uint16_t port, std::string_view token,
               std::span<const std::byte> payload, Clock::time_point deadline, StagingSession* session) {
    const auto addr = endpoint(ipv4, port);
    if (token.size() != ticket_size || payload.empty() || payload.size() > max_bytes)
        throw std::invalid_argument("invalid RDMA frame");
    if (deadline <= Clock::now()) throw std::runtime_error("RDMA deadline expired");
#ifdef AXON_WITH_RDMA
    int fd = session ? session->take(addr.sin_addr.s_addr, port, rclose) : -1;
    if (fd >= 0) {
        std::byte unexpected;
        const auto n = rrecv(fd, &unexpected, 1, MSG_DONTWAIT);
        if (n >= 0 || (errno != EAGAIN && errno != EWOULDBLOCK)) {
            rclose(fd);
            fd = -1;
        }
    }
    const bool connecting = fd < 0;
    if (connecting) {
        if (!rdma_available()) throw std::runtime_error("no active RDMA port");
        if (deadline <= Clock::now()) throw std::runtime_error("RDMA deadline expired");
        fd = rsocket(AF_INET, SOCK_STREAM, 0);
    }
    Stream socket(fd);
    const Transfer stream{socket.fd, deadline};
    if (connecting && rconnect(socket.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
        if (errno != EINPROGRESS) fail("rconnect");
        stream.wait(POLLOUT);
        int error = 0;
        socklen_t size = sizeof(error);
        if (rgetsockopt(socket.fd, SOL_SOCKET, SO_ERROR, &error, &size) < 0) fail("rgetsockopt");
        if (error) throw std::system_error(error, std::generic_category(), "RDMA connect");
    }
    RdmaHeader header;
    const auto length = htonl(static_cast<std::uint32_t>(payload.size()));
    std::memcpy(header.data(), "AXR1", 4);
    std::memcpy(header.data() + 4, &length, sizeof(length));
    std::memcpy(header.data() + 8, token.data(), ticket_size);
    const auto sent = Clock::now();
    stream.write(header);
    stream.write(payload);
    std::byte ack{};
    stream.read({&ack, 1});
    if (ack != std::byte{1}) throw std::runtime_error("RDMA ticket rejected");
    if (session) session->save(std::exchange(socket.fd, -1), addr.sin_addr.s_addr, port, rclose, sent);
#else
    (void)addr;
    (void)session;
    throw std::runtime_error("RDMA support not built");
#endif
}

}  // namespace axon::bulk::detail
