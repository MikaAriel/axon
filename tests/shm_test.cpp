#include "net/shm.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace axon::bulk::detail;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
const std::string ticket(32, '\0');  // Binary, not a C string.
constexpr int seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
bool refuse(std::string_view, SharedView) { return false; }

void check(bool ok) {
    if (!ok) throw std::runtime_error("shared memory regression");
}

void rejects(auto action) {
    try { action(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}

auto fd_count() {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                         std::filesystem::directory_iterator{});
}

int connect_local(const std::string& path, int fd = -1) {
    if (fd < 0) fd = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    check(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    return fd;
}

void descriptor_pressure(const std::string& path) {
    // Change only the disposable child's soft FD limit.
    const pid_t pid = ::fork();
    check(pid >= 0);
    if (!pid) {
        try {
            rlimit limit{};
            check(::getrlimit(RLIMIT_NOFILE, &limit) == 0);
            limit.rlim_cur = std::min<rlim_t>(limit.rlim_cur, 64);
            check(::setrlimit(RLIMIT_NOFILE, &limit) == 0);
            {
                ShmListener listener(path, [](auto, SharedView) { return true; });
                int idle = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
                check(idle >= 0);
                std::array<int, 64> files{};
                std::size_t n = 0;
                while (n < files.size() && (files[n] = ::open("/dev/null", O_RDONLY)) >= 0) ++n;
                check(n && errno == EMFILE);
                connect_local(path, idle);
                std::this_thread::sleep_for(50ms);
                while (n) ::close(files[--n]);
                ::close(idle);
                const std::array payload{std::byte{9}};
                send_shm(path, ticket, payload, Clock::now() + 2s);
            }
            ::_exit(0);
        } catch (...) { ::_exit(1); }
    }
    int status{};
    check(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status));
}

void test_session(const std::string& path) {
    const std::string other = path + ".other";
    StagingSession session;
    SharedView first;
    unsigned staged = 0;
    {
        ShmListener listener(path, [&](std::string_view key, SharedView view) {
            if (key.front() == 'x') return false;
            if (++staged == 1) first = view;
            return view->bytes().front() == std::byte{static_cast<unsigned char>(key.front())};
        });
        ShmListener second(other, [](auto, SharedView view) { return view->bytes().size() == 1; });
        const int silent = connect_local(path);
        auto submit = [&](const std::string& target, char value) {
            const std::array payload{std::byte{static_cast<unsigned char>(value)}};
            send_shm(target, std::string(32, value), payload, Clock::now() + 700ms, &session);
        };
        submit(path, 'a');
        submit(path, 'b');
        check(session.reuse_count() == 1);
        rejects([&] { submit(path, 'x'); });
        const auto after_rejection = session.reuse_count();
        submit(path, 'c');
        check(session.reuse_count() == after_rejection);
        submit(other, 'd'); // Never route a descriptor to an old socket inode.
        check(session.reuse_count() == after_rejection);
        ::close(silent);
    }
    check(staged == 3 && first && first->bytes().front() == std::byte{'a'});
}

// Bypass sender validation to exercise the receiver's own checks.
void malformed(const std::string& path, int fd, std::size_t count, std::size_t length) {
    int socket = connect_local(path);
    char body[33]{};
    iovec data{body, length};
    msghdr msg{};
    msg.msg_iov = &data;
    msg.msg_iovlen = 1;
    alignas(cmsghdr) char control[CMSG_SPACE(3 * sizeof(int))]{};
    if (count) {
        msg.msg_control = control;
        msg.msg_controllen = CMSG_SPACE(count * sizeof(int));
        auto* h = CMSG_FIRSTHDR(&msg);
        h->cmsg_level = SOL_SOCKET;
        h->cmsg_type = SCM_RIGHTS;
        h->cmsg_len = CMSG_LEN(count * sizeof(int));
        int fds[]{fd, fd, fd};
        std::memcpy(CMSG_DATA(h), fds, count * sizeof(int));
    }
    check(::sendmsg(socket, &msg, MSG_NOSIGNAL) == static_cast<ssize_t>(length));
    unsigned char ack = 1;
    check(::recv(socket, &ack, 1, 0) == 1 && ack == 0);
    ::close(socket);
}

void test_transport(const std::string& path) {
    constexpr std::size_t size = 8U << 20;
    int ready[2];
    check(::pipe(ready) == 0);
    pid_t child = ::fork();  // Fork before starting the listener thread.
    check(child >= 0);
    if (!child) {
        ::close(ready[1]);
        char signal;
        if (::read(ready[0], &signal, 1) != 1) ::_exit(1);
        ::close(ready[0]);
        std::vector<std::byte> input(size, std::byte{0x35});
        send_shm(path, ticket, input, Clock::now() + 5s);
        ::_exit(0);
    }
    ::close(ready[0]);
    SharedView retained;
    {
        ShmListener listener(path, [&](std::string_view key, SharedView view) {
            if (key != ticket || retained || view->bytes().size() != size) return false;
            retained = std::move(view);
            return true;
        });
        check(::write(ready[1], "x", 1) == 1);
        ::close(ready[1]);
        int status;
        check(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    check(!std::filesystem::exists(path));
    check(retained && std::ranges::all_of(retained->bytes(),
                                         [](auto b) { return b == std::byte{0x35}; }));
}

void test_validation(const std::string& path) {
    int fd = ::memfd_create("probe", MFD_ALLOW_SEALING | MFD_CLOEXEC);
    check(::write(fd, "A", 1) == 1);
    unsigned calls = 0;
    int idle;
    {
        ShmListener listener(path, [&](std::string_view key, SharedView view) {
            ++calls;
            return key == ticket && view->bytes().size() == 1 && view->bytes()[0] == std::byte{'A'};
        });
        rejects([&] { ShmListener duplicate(path, refuse); });
        auto submit = [&](std::string_view key) { send_shm_fd(path, key, fd, Clock::now() + 2s); };
        rejects([&] { submit(ticket); });
        malformed(path, fd, 1, 32);  // Unsealed.
        check(::fcntl(fd, F_ADD_SEALS, seals) == 0);
        for (auto count : {0, 2, 3}) malformed(path, fd, count, 32);
        for (auto len : {0, 31, 33}) malformed(path, fd, 1, len);
        for (auto size : {0, (32 << 20) + 1}) {
            int invalid = ::memfd_create("oversize", MFD_ALLOW_SEALING | MFD_CLOEXEC);
            check(::ftruncate(invalid, size) == 0 && ::fcntl(invalid, F_ADD_SEALS, seals) == 0);
            malformed(path, invalid, 1, 32);
            ::close(invalid);
        }
        rejects([&] { submit("short"); });
        rejects([&] { send_shm_fd(path, ticket, fd, Clock::now()); });
        rejects([&] { submit(std::string(32, 'X')); });
        submit(ticket);
        check(::fcntl(fd, F_GET_SEALS) == seals);  // Sender borrowed the fd.
        idle = connect_local(path);  // Shutdown must wake a blocked receiver.
    }
    check(calls == 2);
    ::close(idle);
    ::close(fd);
}
}  // namespace

int main() {
    auto before = fd_count();
    char dir[] = "/tmp/axon-shm-XXXXXX";
    check(::mkdtemp(dir) != nullptr);
    std::string path = std::string(dir) + "/socket";
    rejects([&] { ShmListener missing_handler(path, {}); });
    descriptor_pressure(path);
    test_transport(path);
    test_session(path);
    test_validation(path);
    check(::chmod(dir, 0755) == 0);
    rejects([&] { ShmListener insecure(path, refuse); });
    check(::rmdir(dir) == 0);
    check(fd_count() == before);
    std::cout << "PASS: cross-process 8 MiB, memfd ownership, malformed packets, shutdown, fd count\n";
}
