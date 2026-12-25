#include <axon/memory.h>
#include <axon/memory.hpp>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using axon::bulk::Frame;
constexpr auto seal = axon_memory_seal_v1;
static_assert(noexcept(seal(nullptr, 0, nullptr, 0)));

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

auto fd_count() {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                         std::filesystem::directory_iterator{});
}

void sealed_snapshot() {
    char data[]{'A', '\0', 'B'};
    int fd = seal("XY", 2, data, sizeof(data));
    data[0] = 'Z';
    check(fd >= 3 && ::fcntl(fd, F_GETFD) == FD_CLOEXEC, "bad descriptor");
    constexpr int seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
    const int actual = ::fcntl(fd, F_GET_SEALS);
    check(actual >= 0 && (actual & seals) == seals, "missing seals");
    check(::pwrite(fd, data, 1, 0) < 0 && errno == EPERM, "write allowed");
    check(::ftruncate(fd, 4) < 0 && ::ftruncate(fd, 6) < 0, "resize allowed");
    check(::mmap(nullptr, 5, PROT_WRITE, MAP_SHARED, fd, 0) == MAP_FAILED, "writable mapping");
    check(::lseek(fd, 0, SEEK_END) == 5, "wrong frame size");
    void* view = ::mmap(nullptr, 5, PROT_READ, MAP_SHARED, fd, 0);
    check(view != MAP_FAILED && ::close(fd) == 0, "mapping failed");
    check(std::memcmp(view, "XYA\0B", 5) == 0, "snapshot changed");
    check(::munmap(view, 5) == 0, "unmap failed");

    fd = seal(nullptr, 0, data, sizeof(data));
    char copy[sizeof(data)];
    check(fd >= 3 && ::read(fd, copy, sizeof(copy)) == sizeof(copy) &&
          std::memcmp(copy, data, sizeof(copy)) == 0, "prefix-free frame");
    check(::close(fd) == 0, "close failed");
}

void frame_lifetime() {
    int fd;
    {
        auto frame = Frame::sealed(1, [](auto dst) { dst[0] = std::byte{42}; });
        check(::close(frame.duplicate_fd()) == 0, "first duplicate");
        fd = frame.duplicate_fd();
        check(frame.bytes().front() == std::byte{42}, "frame no longer readable");
    }
    std::byte value{};
    check(::read(fd, &value, 1) == 1 && value == std::byte{42}, "duplicate lost after destruction");
    check(::close(fd) == 0, "close duplicate");
    try {
        (void)Frame(std::vector<std::byte>(1)).duplicate_fd();
        throw std::runtime_error("heap frame exported");
    } catch (const std::logic_error&) {}
    struct Interrupted {};
    try {
        (void)Frame::sealed(1, [](auto) { throw Interrupted{}; });
        throw std::runtime_error("producer failure ignored");
    } catch (Interrupted) {}
}

void invalid_ranges() {
    check(seal(nullptr, 1, "a", 1) == -EINVAL, "missing prefix");
    check(seal("x", 1, nullptr, 1) == -EINVAL, "missing data");
    check(seal(nullptr, 0, "", 0) == -EINVAL, "empty data");
    const auto* end = reinterpret_cast<const void*>(UINTPTR_MAX);
    check(seal(end, 1, "a", 1) == -EOVERFLOW, "prefix address wrap");
    check(seal(nullptr, 0, end, 1) == -EOVERFLOW, "data address wrap");
    check(seal("a", SIZE_MAX / 2 + 1, "b", SIZE_MAX / 2 + 1) == -EOVERFLOW, "size wrap");
    check(seal("a", PTRDIFF_MAX, "b", 1) == -EOVERFLOW, "oversize frame");
}
}  // namespace

int main() {
    const auto before = fd_count();
    sealed_snapshot();
    frame_lifetime();
    invalid_ranges();
    check(fd_count() == before, "descriptor leak");
}
