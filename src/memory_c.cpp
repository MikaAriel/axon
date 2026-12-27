#include "c_alias.hpp"
#include <axon/memory.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>
#include <utility>

namespace {
bool wraps(const void* ptr, std::size_t size) noexcept {
    return size > std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(ptr);
}

struct Descriptor {
    int fd;
    ~Descriptor() { if (fd >= 0) ::close(fd); }
};

// A short write may finish in either input. Keep the returned fd positioned
// at zero, including when the kernel splits a large transfer.
int write_all(int fd, iovec* parts, int count) noexcept {
    off_t offset = 0;
    while (count) {
        const auto written = ::pwritev(fd, parts, count, offset);
        if (written < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (!written) return -EIO;
        offset += written;
        auto n = static_cast<std::size_t>(written);
        while (count && n >= parts->iov_len) {
            n -= parts->iov_len;
            ++parts;
            --count;
        }
        if (n) {
            parts->iov_base = static_cast<std::byte*>(parts->iov_base) + n;
            parts->iov_len -= n;
        }
    }
    return 0;
}
}  // namespace

extern "C" int axon_memory_seal(const void* prefix, std::size_t prefix_size,
                                   const void* data, std::size_t data_size) noexcept {
    if (!data || !data_size || (!prefix && prefix_size)) return -EINVAL;
    if (prefix_size > std::numeric_limits<std::size_t>::max() - data_size ||
        wraps(prefix, prefix_size) || wraps(data, data_size))
        return -EOVERFLOW;

    const auto size = prefix_size + data_size;
    if (!std::in_range<off_t>(size) || !std::in_range<std::ptrdiff_t>(size))
        return -EOVERFLOW;

    // This ABI exports only a descriptor. Neither side of the copy needs a
    // new userspace mapping in the writer. Reserve space before writing.
    Descriptor file{::memfd_create("axon-frame", MFD_CLOEXEC | MFD_ALLOW_SEALING)};
    if (file.fd < 0) return -errno;
    while (::fallocate(file.fd, 0, 0, static_cast<off_t>(size)) < 0) {
        if (errno != EINTR) return -errno;
    }
    iovec parts[]{{const_cast<void*>(prefix), prefix_size}, {const_cast<void*>(data), data_size}};
    const int skip = prefix_size == 0;
    if (const auto error = write_all(file.fd, parts + skip, 2 - skip)) return error;

    constexpr int seals = F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
    if (::fcntl(file.fd, F_ADD_SEALS, seals) < 0) return -errno;
    if (file.fd >= 3) return std::exchange(file.fd, -1);
    const int copy = ::fcntl(file.fd, F_DUPFD_CLOEXEC, 3);
    return copy < 0 ? -errno : copy;
}

AXON_C_ALIAS(axon_memory_seal_v1, axon_memory_seal);
