#include <axon/memory.h>
#include <axon/memory/frame.hpp>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <system_error>

namespace {
bool wraps(const void* ptr, std::size_t size) noexcept {
    return size > std::numeric_limits<std::uintptr_t>::max() - reinterpret_cast<std::uintptr_t>(ptr);
}
}  // namespace

extern "C" int axon_memory_seal_v1(const void* prefix, std::size_t prefix_size,
                                   const void* data, std::size_t data_size) noexcept try {
    if (!data || !data_size || (!prefix && prefix_size)) return -EINVAL;
    if (prefix_size > std::numeric_limits<std::size_t>::max() - data_size ||
        wraps(prefix, prefix_size) || wraps(data, data_size))
        return -EOVERFLOW;

    auto frame = axon::bulk::Frame::sealed(prefix_size + data_size, [&](std::span<std::byte> dst) {
        if (prefix_size) std::memcpy(dst.data(), prefix, prefix_size);
        std::memcpy(dst.data() + prefix_size, data, data_size);
    });
    return frame.duplicate_fd();
} catch (const std::system_error& error) {
    return -error.code().value();
} catch (const std::bad_alloc&) {
    return -ENOMEM;
} catch (...) {
    return -EIO;
}
