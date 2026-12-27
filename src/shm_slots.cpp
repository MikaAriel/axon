#include <axon/net/shm_slots.hpp>

#include "net/constraints.hpp"
#include "net/slot_window.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace axon::bulk {
namespace {
struct Fd {
    int fd = -1;
    explicit Fd(int value = -1) : fd(value) {}
    Fd(const Fd&) = delete;
    Fd(Fd&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    ~Fd() { if (fd >= 0) ::close(fd); }
};
struct Mapping {
    void* address = MAP_FAILED;
    std::size_t size = 0;
    ~Mapping() { if (address != MAP_FAILED) ::munmap(address, size); }
    void map(int fd, std::size_t length, bool write) {
        size = length;
        address = ::mmap(nullptr, size, PROT_READ | (write ? PROT_WRITE : 0), MAP_SHARED, fd, 0);
        if (address == MAP_FAILED) throw status::unavailable;
    }
};
struct Packet {
    std::uint64_t magic, op;
    Loan loan;
    std::uint64_t reply;
};
static_assert(sizeof(Packet) == 7 * sizeof(std::uint64_t));
constexpr std::uint64_t magic = 0x41584f4e53484d01ULL; // AXONSHM, version 1, local endian
enum : std::uint64_t { offer = 1, ready, data, ack };
constexpr std::size_t line = 64;
constexpr int seals = F_SEAL_FUTURE_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;

void require(bool ok) { if (!ok) throw status::invalid; }
void available(bool ok) { if (!ok) throw status::unavailable; }
void current(context ctx) {
    if (ctx.stop.stop_requested()) throw status::cancelled;
    if (clock::now() >= ctx.deadline) throw status::expired;
}
void verify_peer(int fd) {
    auto option = [&](int name, auto& value) {
        socklen_t size = sizeof(value);
        require(::getsockopt(fd, SOL_SOCKET, name, &value, &size) == 0 && size == sizeof(value));
    };
    int domain{}, type{};
    ucred peer{};
    option(SO_DOMAIN, domain);
    option(SO_TYPE, type);
    option(SO_PEERCRED, peer);
    require(domain == AF_UNIX && type == SOCK_SEQPACKET);
    if (peer.uid != ::geteuid() || peer.pid <= 0) throw status::denied;
    available(::fcntl(fd, F_SETFD, FD_CLOEXEC) == 0);
}

void transfer(int fd, msghdr& message, context ctx, bool sending) {
    using namespace std::chrono;
    pollfd p{fd, short(sending ? POLLOUT : POLLIN), 0};
    for (;;) {
        current(ctx);
        auto ms = std::clamp(ceil<milliseconds>(ctx.deadline - clock::now()), 1ms, 10ms);
        int rc = ::poll(&p, 1, int(ms.count()));
        if (!rc || (rc < 0 && errno == EINTR)) continue;
        available(rc > 0 && (p.revents & p.events));
        current(ctx);
        auto n = sending ? ::sendmsg(fd, &message, MSG_NOSIGNAL | MSG_DONTWAIT) :
                           ::recvmsg(fd, &message, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
        if (n < 0 && (errno == EAGAIN || errno == EINTR)) continue;
        available(n >= 0);
        // Receive-side size checks follow ancillary descriptor cleanup.
        if (sending) available(n == sizeof(Packet));
        else if (n != sizeof(Packet)) message.msg_flags |= MSG_TRUNC;
        return;
    }
}
void transmit(int fd, Packet packet, context ctx, int descriptor = -1) {
    iovec io{&packet, sizeof(packet)};
    msghdr message{};
    message.msg_iov = &io;
    message.msg_iovlen = 1;
    alignas(cmsghdr) std::byte ancillary[CMSG_SPACE(sizeof(int))]{};
    if (descriptor >= 0) {
        message.msg_control = ancillary;
        message.msg_controllen = sizeof(ancillary);
        auto* c = CMSG_FIRSTHDR(&message);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(c), &descriptor, sizeof(int));
    }
    transfer(fd, message, ctx, true);
}
Packet receive(int fd, context ctx, std::uint64_t op, Fd* descriptor = nullptr) {
    Packet packet{};
    iovec io{&packet, sizeof(packet)};
    alignas(cmsghdr) std::byte ancillary[CMSG_SPACE(sizeof(int))]{};
    msghdr message{};
    message.msg_iov = &io;
    message.msg_iovlen = 1;
    message.msg_control = ancillary;
    message.msg_controllen = sizeof(ancillary);
    transfer(fd, message, ctx, false);
    bool extra = false;
    for (auto* c = CMSG_FIRSTHDR(&message); c; c = CMSG_NXTHDR(&message, c)) {
        if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) { extra = true; continue; }
        const auto count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        for (std::size_t i = 0; i < count; ++i) {
            int received;
            std::memcpy(&received, CMSG_DATA(c) + i * sizeof(int), sizeof(int));
            if (descriptor && descriptor->fd < 0) descriptor->fd = received;
            else { ::close(received); extra = true; }
        }
    }
    require(!extra && (!descriptor || descriptor->fd >= 0) &&
            !(message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) &&
            packet.magic == magic && packet.op == op);
    return packet;
}
struct Enter {
    std::atomic_flag& flag;
    bool acquired = !flag.test_and_set(std::memory_order_acquire);
    ~Enter() { if (acquired) flag.clear(std::memory_order_release); }
};
std::unexpected<failure> reject(status reason, delivery sent = delivery::not_sent) {
    return std::unexpected(failure{reason, sent});
}
} // namespace

struct TrustedSlots::State {
    Fd socket;
    SlotRole role;
    memory::Reservation reservation;
    Mapping mapping;
    std::size_t slots, capacity, stride;
    std::uint64_t generation{};
    detail::SlotWindow window;
    std::array<std::uint64_t, detail::max_pending> lengths{};
    std::atomic_flag active{};
    std::atomic<bool> failed{};

    State(Fd fd, SlotRole mode, const SlotOptions& cfg, context ctx)
        : socket(std::move(fd)), role(mode), slots(cfg.slots), capacity(cfg.slot_bytes) {
        current(ctx);
        verify_peer(socket.fd);
        require(cfg.shm_budget && slots && slots <= detail::max_pending && capacity &&
                capacity <= 32 * 1024 * 1024);
        stride = line + ((capacity + line - 1) / line) * line;
        require(slots <= detail::pending_bytes / stride);
        const auto size = slots * stride;
        reservation = cfg.shm_budget->reserve(size);
        if (role == SlotRole::producer) {
            available(::getrandom(&generation, sizeof(generation), 0) == sizeof(generation) && generation);
            Fd file(::memfd_create("axon-slots", MFD_CLOEXEC | MFD_ALLOW_SEALING));
            available(file.fd >= 0 && ::fallocate(file.fd, 0, 0, size) == 0);
            mapping.map(file.fd, size, true);
            // Only our already-live mapping retains write access. The peer
            // receives an O_RDONLY fd and cannot create writable shared views.
            available(::fcntl(file.fd, F_ADD_SEALS, seals) == 0);
            const auto path = "/proc/self/fd/" + std::to_string(file.fd);
            Fd reader(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
            available(reader.fd >= 0);
            const Loan geometry{generation, slots, 0, capacity};
            transmit(socket.fd, {magic, offer, geometry, 0}, ctx, reader.fd);
            const auto response = receive(socket.fd, ctx, ready);
            require(response.loan == geometry && !response.reply);
        } else {
            require(role == SlotRole::consumer);
            Fd reader;
            const auto hello = receive(socket.fd, ctx, offer, &reader);
            generation = hello.loan.generation;
            require(generation && hello.loan == Loan{generation, slots, 0, capacity} && !hello.reply);
            struct stat info{};
            const auto flags = ::fcntl(reader.fd, F_GETFL);
            require(flags >= 0 && (flags & O_ACCMODE) == O_RDONLY &&
                    ::fcntl(reader.fd, F_GET_SEALS) == seals &&
                    ::fstat(reader.fd, &info) == 0 && S_ISREG(info.st_mode) &&
                    info.st_size == static_cast<off_t>(size));
            mapping.map(reader.fd, size, false);
            transmit(socket.fd, {magic, ready, hello.loan, 0}, ctx);
        }
    }

    auto sequence(std::size_t slot) {
        static_assert(std::atomic_ref<std::uint32_t>::is_always_lock_free);
        auto* p = static_cast<std::byte*>(mapping.address) + slot * stride;
        return std::atomic_ref(*reinterpret_cast<std::uint32_t*>(p));
    }
    std::span<std::byte> bytes(std::size_t slot, std::size_t count) {
        return {static_cast<std::byte*>(mapping.address) + slot * stride + line, count};
    }
    std::unexpected<failure> quarantine(status reason, delivery sent) {
        failed = true;
        ::shutdown(socket.fd, SHUT_RDWR);
        return reject(reason, sent);
    }
};

TrustedSlots::TrustedSlots(int fd, SlotRole role, SlotOptions cfg, context ctx) {
    Fd owned(fd);
    try { state_ = std::make_unique<State>(std::move(owned), role, cfg, ctx); }
    catch (status) { throw std::runtime_error("trusted SHM negotiation failed"); }
}
TrustedSlots::~TrustedSlots() = default;
bool TrustedSlots::quarantined() const noexcept { return state_->failed; }
bool TrustedSlots::idle_producer() const noexcept {
    const auto& s = *state_;
    return s.role == SlotRole::producer && !s.failed && s.window.idle() && !s.window.exhausted();
}
void TrustedSlots::interrupt() noexcept {
    state_->failed = true;
    ::shutdown(state_->socket.fd, SHUT_RDWR);
}

result<Loan> TrustedSlots::publish(context ctx, std::size_t size, const Producer& fill) {
    auto& s = *state_;
    Enter guard{s.active};
    if (!guard.acquired) return reject(status::busy);
    if (s.failed) return reject(status::closed);
    if (s.role != SlotRole::producer || !size || size > s.capacity || !fill) return reject(status::invalid);
    if (s.window.exhausted()) {
        // Keep the socket open for acknowledge() until every prior loan drains.
        if (!s.window.idle()) return reject(status::closed);
        return s.quarantine(status::closed, delivery::not_sent);
    }
    if (s.window.full(s.slots)) return reject(status::busy);
    const Loan loan = s.window.issue(s.generation, s.slots, size);
    const auto index = loan.slot;
    try {
        current(ctx);
        fill(s.bytes(index, size));
        current(ctx);
    } catch (status why) { return reject(why); }
      catch (...) { return reject(status::internal); }
    // This marker may be zero. A slot's preceding publication differs by
    // 1..32, and the reader must ACK it before this slot can be rewritten.
    s.sequence(index).store(s.window.marker(), std::memory_order_release);
    try { transmit(s.socket.fd, {magic, data, loan, 0}, ctx); }
    catch (status why) { return s.quarantine(why, delivery::uncertain); }
    s.lengths[index] = size;
    ++s.window.next;
    return loan;
}

result<LoanReply> TrustedSlots::acknowledge(context ctx) {
    auto& s = *state_;
    Enter guard{s.active};
    if (!guard.acquired) return reject(status::busy);
    if (s.failed) return reject(status::closed);
    if (s.role != SlotRole::producer || s.window.idle()) return reject(status::invalid);
    try {
        auto packet = receive(s.socket.fd, ctx, ack);
        const auto index = (s.window.oldest - 1) % s.slots;
        require(s.window.matches_ack(packet.loan, s.generation, s.slots, s.lengths[index]));
        ++s.window.oldest;
        return LoanReply{packet.loan, packet.reply};
    } catch (status why) { return s.quarantine(why, delivery::uncertain); }
}

result<LoanReply> TrustedSlots::consume(context ctx, const Handler& handler) {
    auto& s = *state_;
    Enter guard{s.active};
    if (!guard.acquired) return reject(status::busy);
    if (s.failed) return reject(status::closed);
    if (s.role != SlotRole::consumer || !handler) return reject(status::invalid);
    if (s.window.exhausted()) return s.quarantine(status::closed, delivery::not_sent);
    try {
        const auto packet = receive(s.socket.fd, ctx, data);
        const auto& loan = packet.loan;
        require(!packet.reply && s.window.matches(loan, s.generation, s.slots, s.capacity) &&
                s.sequence(loan.slot).load(std::memory_order_acquire) == s.window.marker());
        current(ctx);
        const auto reply = handler(ctx, s.bytes(loan.slot, loan.bytes));
        // No ACK until the last synchronous reader has returned.
        transmit(s.socket.fd, {magic, ack, loan, reply}, ctx);
        ++s.window.next;
        return LoanReply{loan, reply};
    } catch (status why) { return s.quarantine(why, delivery::uncertain); }
      catch (...) { return s.quarantine(status::internal, delivery::uncertain); }
}
}  // namespace axon::bulk
