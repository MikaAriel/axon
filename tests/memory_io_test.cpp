// Link memory_c.cpp directly so --wrap intercepts the writer's libc calls.
#include <axon/memory.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iterator>
#include <sys/uio.h>
#include <unistd.h>

namespace {
enum class Fault { split, stalled, full, seal };
Fault fault;
int calls, writer_fd;

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

auto descriptors() {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                         std::filesystem::directory_iterator{});
}

void exercise(Fault mode, int expected, int writes) {
    const auto before = descriptors();
    fault = mode;
    calls = 0;
    writer_fd = -1;
    constexpr char bytes[] = "HEADabc\0def";
    constexpr auto size = sizeof(bytes) - 1;
    int fd = axon_memory_seal_v1(bytes, 4, bytes + 4, size - 4);
    check(calls == writes, "unexpected pwritev count");
    if (expected) {
        check(fd == -expected, "wrong error after injected failure");
    } else {
        check(fd >= 3 && ::fcntl(fd, F_GETFD) == FD_CLOEXEC, "bad exported descriptor");
        constexpr int seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
        int actual = ::fcntl(fd, F_GET_SEALS);
        check(actual >= 0 && (actual & seals) == seals, "missing seals");
        check(::lseek(fd, 0, SEEK_CUR) == 0, "file offset moved");
        char got[size + 1];
        check(::read(fd, got, sizeof(got)) == size && !std::memcmp(got, bytes, size),
              "short writes changed frame size or bytes");
        check(::close(fd) == 0, "close failed");
    }
    check(descriptors() == before, "descriptor leaked");
}
}  // namespace

// glibc redirects pwritev to pwritev64 on 32-bit large-file builds.
#ifdef __USE_FILE_OFFSET64
#define __wrap_pwritev __wrap_pwritev64
#define __real_pwritev __real_pwritev64
#endif
extern "C" ssize_t __real_pwritev(int, const iovec*, int, off_t);
extern "C" ssize_t __wrap_pwritev(int fd, const iovec* parts, int count, off_t offset) {
    writer_fd = fd;
    check(++calls <= 5 && count > 0 && count <= 2, "invalid write or retry loop");
    if (fault == Fault::stalled) return 0;
    if (fault == Fault::split && calls == 1) {
        errno = EINTR;
        return -1;
    }
    if (fault == Fault::full && calls == 2) {
        errno = ENOSPC;
        return -1;
    }
    if (fault == Fault::seal) {
        // Permit writing but make the subsequent real F_ADD_SEALS fail.
        check(::fcntl(fd, F_ADD_SEALS, F_SEAL_SEAL) == 0, "cannot inject seal failure");
        return __real_pwritev(fd, parts, count, offset);
    }
    // Three bytes per call ends inside HEAD, crosses the boundary, then
    // ends inside the payload. The final call consumes the last two bytes.
    iovec batch[2];
    int used = 0;
    for (std::size_t left = 3; used < count && left; ++used) {
        batch[used] = parts[used];
        batch[used].iov_len = std::min(left, parts[used].iov_len);
        left -= batch[used].iov_len;
    }
    return __real_pwritev(fd, batch, used, offset);
}

int main() {
    const auto before = descriptors();
    exercise(Fault::split, 0, 5);
    exercise(Fault::stalled, EIO, 1);
    exercise(Fault::full, ENOSPC, 2);
    exercise(Fault::seal, EPERM, 1);

    const int flags = ::fcntl(STDIN_FILENO, F_GETFD);
    const int saved = ::fcntl(STDIN_FILENO, F_DUPFD_CLOEXEC, 3);
    if (flags >= 0) check(saved >= 3 && ::close(STDIN_FILENO) == 0, "cannot close stdin");
    exercise(Fault::split, 0, 5);
    check(writer_fd == STDIN_FILENO && ::fcntl(STDIN_FILENO, F_GETFD) < 0 && errno == EBADF,
          "low descriptor not reclaimed");
    if (flags >= 0) {
        check(::dup2(saved, STDIN_FILENO) == STDIN_FILENO &&
              ::fcntl(STDIN_FILENO, F_SETFD, flags) == 0 && ::close(saved) == 0, "cannot restore stdin");
    }
    check(descriptors() == before, "descriptor count changed");
}
