#include "net/shm.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace axon::bulk::detail {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t ticket_size = 32;
constexpr std::size_t max_size = 32 * 1024 * 1024;
constexpr int seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;

int checked(int rc, const char* operation) {
    if (rc < 0) throw std::system_error(errno, std::generic_category(), operation);
    return rc;
}

struct Fd {
    explicit Fd(int fd = -1) : value(fd) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { if (value >= 0) ::close(value); }
    int value;
};

int open_socket() {
    return checked(::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0),
                   "shared memory socket");
}

sockaddr_un address(const std::string& path) {
    sockaddr_un addr{};
    const std::filesystem::path file(path);
    const auto dir = file.parent_path();
    struct stat st{};
    if (!file.is_absolute() || file.filename().empty() || file.filename() == "." ||
        file.filename() == ".." || path.find('\0') != std::string::npos ||
        path.size() >= sizeof(addr.sun_path) || std::filesystem::canonical(dir) != dir ||
        ::lstat(dir.c_str(), &st) < 0 || !S_ISDIR(st.st_mode) ||
        st.st_uid != ::geteuid() || (st.st_mode & 0077))
        throw std::invalid_argument("expected socket in private service directory");
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    return addr;
}

bool same_user(int socket) {
    ucred credentials{};
    socklen_t length = sizeof(credentials);
    return ::getsockopt(socket, SOL_SOCKET, SO_PEERCRED, &credentials, &length) == 0 &&
           length == sizeof(credentials) && credentials.uid == ::geteuid();
}

// The listener's stop descriptor also interrupts an idle accepted connection.
bool readable(int socket, int stop, Clock::time_point deadline) {
    pollfd events[]{{socket, POLLIN, 0}, {stop, POLLIN, 0}};
    for (;;) {
        int timeout = -1;
        if (deadline != Clock::time_point::max()) {
            const auto now = Clock::now();
            if (now >= deadline) return false;
            auto ms = std::chrono::ceil<std::chrono::milliseconds>(deadline - now).count();
            timeout = static_cast<int>(std::min<decltype(ms)>(ms, INT_MAX));
        }
        int n = ::poll(events, 2, timeout);
        if (n < 0 && errno == EINTR) continue;
        return n > 0 && !events[1].revents && (events[0].revents & POLLIN);
    }
}

bool stage(int socket, const ShmListener::DescriptorHandler& handle) {
    char ticket[ticket_size];
    iovec data{ticket, sizeof(ticket)};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr packet{};
    packet.msg_iov = &data;
    packet.msg_iovlen = 1;
    packet.msg_control = control;
    packet.msg_controllen = sizeof(control);
    const auto bytes = ::recvmsg(socket, &packet, MSG_CMSG_CLOEXEC);
    if (bytes < 0) return false;

    // Even a truncated or empty packet can install descriptors. A padded
    // control buffer for one descriptor can actually fit two on 64-bit Linux.
    Fd received;
    bool valid = bytes == sizeof(ticket) && !(packet.msg_flags & (MSG_TRUNC | MSG_CTRUNC));
    for (auto* h = CMSG_FIRSTHDR(&packet); h; h = CMSG_NXTHDR(&packet, h)) {
        if (h->cmsg_level != SOL_SOCKET || h->cmsg_type != SCM_RIGHTS) {
            valid = false;
            continue;
        }
        const auto count = (h->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        for (std::size_t i = 0; i < count; ++i) {
            int fd;
            std::memcpy(&fd, CMSG_DATA(h) + i * sizeof(fd), sizeof(fd));
            if (received.value == -1) received.value = fd;
            else { ::close(fd); valid = false; }
        }
    }
    return valid && received.value >= 0 &&
           handle({ticket, sizeof(ticket)}, received.value);
}

std::size_t sealed_size(int fd) {
    // Verify the seals before fstat to rule out a concurrent truncate.
    const int flags = checked(::fcntl(fd, F_GET_SEALS), "inspect shared memory seals");
    struct stat st{};
    checked(::fstat(fd, &st), "inspect shared memory size");
    if ((flags & seals) != seals || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || static_cast<std::size_t>(st.st_size) > max_size)
        throw std::invalid_argument("invalid shared memory descriptor");
    return static_cast<std::size_t>(st.st_size);
}

void check_time(Clock::time_point deadline) {
    if (Clock::now() >= deadline) throw std::runtime_error("shm deadline expired");
}
}  // namespace

Mapping::Mapping(int fd, std::size_t expected_bytes) : size_(sealed_size(fd)) {
    if (expected_bytes && size_ != expected_bytes)
        throw std::invalid_argument("descriptor size does not match reservation");
    address_ = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
    if (address_ == MAP_FAILED)
        throw std::system_error(errno, std::generic_category(), "map shared memory");
}

Mapping::~Mapping() { ::munmap(address_, size_); }

std::span<const std::byte> Mapping::bytes() const noexcept {
    return {static_cast<const std::byte*>(address_), size_};
}

struct ShmListener::State {
    const std::string path;
    const DescriptorHandler handle;
    const Fd server{open_socket()};
    const Fd stop{checked(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK), "open stop event")};
    struct stat socket_file{};
    std::thread worker;

    State(const std::string& name, DescriptorHandler handler) : path(name), handle(std::move(handler)) {
        if (!handle) throw std::invalid_argument("missing shm handler");
        auto addr = address(path);
        checked(::bind(server.value, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), "bind shm");
        try {
            checked(::lstat(path.c_str(), &socket_file), "inspect shm socket");
            checked(::listen(server.value, 64), "listen shm");
            worker = std::thread([this] { run(); });
        } catch (...) {
            cleanup();
            throw;
        }
    }

    void cleanup() const noexcept {
        struct stat st{};
        if (::lstat(path.c_str(), &st) == 0 && st.st_dev == socket_file.st_dev &&
            st.st_ino == socket_file.st_ino) ::unlink(path.c_str());
    }

    ~State() {
        while (::eventfd_write(stop.value, 1) < 0 && errno == EINTR) {}
        worker.join();
        cleanup();
    }

    void run() const noexcept {
        while (readable(server.value, stop.value, Clock::time_point::max())) {
            Fd client(::accept4(server.value, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC));
            if (client.value < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) continue;
                return;
            }
            if (!same_user(client.value) ||
                !readable(client.value, stop.value, Clock::now() + std::chrono::seconds(1)))
                continue;
            unsigned char accepted = 0;
            try { accepted = stage(client.value, handle); }
            catch (...) { /* Invalid descriptors and handler failures reject only this ticket. */ }
            ::send(client.value, &accepted, 1, MSG_NOSIGNAL);
        }
    }
};

ShmListener::ShmListener(const std::string& path, ShmHandler handler) {
    if (!handler) throw std::invalid_argument("missing shm handler");
    state_ = std::make_unique<State>(path, [handle = std::move(handler)](std::string_view token, int fd) {
        return handle(token, std::make_shared<Mapping>(fd));
    });
}
ShmListener::ShmListener(const std::string& path, Ticketed, DescriptorHandler handler)
    : state_(std::make_unique<State>(path, std::move(handler))) {}
ShmListener::~ShmListener() = default;

void send_shm(const std::string& path, std::string_view token,
              std::span<const std::byte> payload, Clock::time_point deadline) {
    if (token.size() != ticket_size || payload.empty() || payload.size() > max_size)
        throw std::invalid_argument("invalid shm ticket or payload size");
    check_time(deadline);
    Fd fd(checked(::memfd_create("axon", MFD_CLOEXEC | MFD_ALLOW_SEALING), "create memfd"));
    while (!payload.empty()) {
        check_time(deadline);
        const auto n = ::write(fd.value, payload.data(), payload.size());
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::system_error(n < 0 ? errno : EIO, std::generic_category(), "write memfd");
        payload = payload.subspan(static_cast<std::size_t>(n));
    }
    checked(::fcntl(fd.value, F_ADD_SEALS, seals), "seal memfd");
    send_shm_fd(path, token, fd.value, deadline);
}

void send_shm_fd(const std::string& path, std::string_view token,
                 int sealed_fd, Clock::time_point deadline) {
    if (token.size() != ticket_size) throw std::invalid_argument("invalid shm ticket");
    check_time(deadline);
    sealed_size(sealed_fd);
    auto addr = address(path);
    struct stat st{};
    if (::lstat(path.c_str(), &st) < 0 || !S_ISSOCK(st.st_mode) || st.st_uid != ::geteuid())
        throw std::runtime_error("missing or untrusted shm socket");
    Fd client(open_socket());
    checked(::connect(client.value, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), "connect shm");
    if (!same_user(client.value)) throw std::runtime_error("untrusted shm peer");
    iovec data{const_cast<char*>(token.data()), token.size()};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    msghdr packet{};
    packet.msg_iov = &data;
    packet.msg_iovlen = 1;
    packet.msg_control = control;
    packet.msg_controllen = sizeof(control);
    auto* h = CMSG_FIRSTHDR(&packet);
    h->cmsg_level = SOL_SOCKET;
    h->cmsg_type = SCM_RIGHTS;
    h->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(h), &sealed_fd, sizeof(int));
    check_time(deadline);
    if (::sendmsg(client.value, &packet, MSG_NOSIGNAL) != ticket_size)
        throw std::runtime_error("shm descriptor send failed");
    unsigned char ack[2]{};
    if (!readable(client.value, -1, deadline) || Clock::now() >= deadline ||
        ::recv(client.value, ack, sizeof(ack), 0) != 1 || ack[0] != 1)
        throw std::runtime_error("shm staging rejected or not acknowledged");
}
}  // namespace axon::bulk::detail
