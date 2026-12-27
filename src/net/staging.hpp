#pragma once

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <sys/types.h>
#include <unistd.h>
#include <utility>

namespace axon::bulk::detail {

enum class AcceptError { retry, backoff, fatal };

constexpr AcceptError accept_error(int error) noexcept {
    if (error == EINTR || error == EAGAIN || error == EWOULDBLOCK)
        return AcceptError::retry;
    // Linux may surface an error from the pending connection on accept().
    // Keep resource pressure and aborted connections local to the attempt.
    switch (error) {
    case ECONNABORTED: case ECONNRESET: case ETIMEDOUT: case EPROTO:
    case ENETDOWN: case ENOPROTOOPT: case EHOSTDOWN: case ENONET:
    case EHOSTUNREACH: case EOPNOTSUPP: case ENETUNREACH: case EPERM:
    case EMFILE: case ENFILE: case ENOBUFS: case ENOMEM:
        return AcceptError::backoff;
    default:
        return AcceptError::fatal;
    }
}

// One dispatch lane owns each session in its negotiated Link. A checked-out
// descriptor belongs to the current transfer until the staging ACK succeeds.
// No ticket, payload, mapping, or unacknowledged transfer is cached here.
class StagingSession {
    using Clock = std::chrono::steady_clock;
    int fd_ = -1;
    pid_t owner_{};
    uid_t uid_{};
    Clock::time_point expires_{};
    std::uint64_t address_{}, endpoint_{};
    int (*close_)(int){};
    std::uint64_t reused_{};

public:
    static constexpr auto idle = std::chrono::milliseconds(1000);
    StagingSession() = default;
    StagingSession(const StagingSession&) = delete;
    StagingSession& operator=(const StagingSession&) = delete;
    ~StagingSession() { reset(); }
    void reset() noexcept {
        if (fd_ >= 0) close_(std::exchange(fd_, -1));
    }
    int take(std::uint64_t address, std::uint64_t endpoint, int (*close)(int)) noexcept {
        if (fd_ >= 0 && close_ == close && owner_ == ::getpid() && uid_ == ::geteuid() &&
            address_ == address && endpoint_ == endpoint && Clock::now() < expires_) {
            ++reused_;
            return std::exchange(fd_, -1);
        }
        reset();
        return -1;
    }
    void save(int fd, std::uint64_t address, std::uint64_t endpoint,
              int (*close)(int), Clock::time_point sent) noexcept {
        reset();
        fd_ = fd;
        owner_ = ::getpid();
        uid_ = ::geteuid();
        address_ = address;
        endpoint_ = endpoint;
        close_ = close;
        // Use the send time, not ACK arrival. Leave headroom before the
        // receiver's idle deadline even if the ACK spent time in a queue.
        expires_ = sent + idle / 2;
    }
    std::uint64_t reuse_count() const noexcept { return reused_; }
};

}  // namespace axon::bulk::detail
