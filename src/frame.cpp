#include <axon/memory/frame.hpp>
#include <axon/memory/budget.hpp>

#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace axon::bulk {
namespace {
void check(int code, const char* operation) {
    if (code < 0) throw std::system_error(errno, std::generic_category(), operation);
}
}  // namespace

struct Frame::Storage {
    memory::Reservation reservation;
    std::vector<std::byte> owned;
    int fd = -1;
    void* mapping = MAP_FAILED;
    std::size_t size = 0;
    ~Storage() {
        if (mapping != MAP_FAILED) ::munmap(mapping, size);
        if (fd >= 0) ::close(fd);
    }
    void map(int permissions) {
        mapping = ::mmap(nullptr, size, permissions, MAP_SHARED, fd, 0);
        if (mapping == MAP_FAILED) check(-1, "mmap");
    }
};

Frame::Frame(std::vector<std::byte>&& bytes) {
    auto storage = std::make_shared<Storage>();
    storage->owned = std::move(bytes);
    data_ = std::move(storage);
}

Frame Frame::sealed(std::size_t size, const Producer& fill) {
    if (!size || !fill) throw std::invalid_argument("sealed frame needs a size and producer");
    if (!std::in_range<off_t>(size) || !std::in_range<std::ptrdiff_t>(size))
        throw std::system_error(EOVERFLOW, std::generic_category(), "frame size");
    return produce(size, true, fill);
}

int Frame::duplicate_fd() const {
    if (descriptor() < 0) throw std::logic_error("frame has no sealed descriptor");
    const int copy = ::fcntl(descriptor(), F_DUPFD_CLOEXEC, 3);
    check(copy, "duplicate sealed frame");
    return copy;
}

Frame Frame::produce(std::size_t size, bool shared, const Producer& fill,
                     const std::shared_ptr<memory::MemoryBudget>& budget, Timings* times) {
    std::shared_ptr<Storage> storage;
    if (budget) {
        try {
            auto reservation = budget->reserve(size);
            // The SHM allowance measures mapped bytes. Ordinary heap frames
            // also account for their ownership metadata and control block.
            storage = shared ? std::make_shared<Storage>() :
                std::allocate_shared<Storage>(memory::BudgetAllocator<Storage>{budget});
            storage->reservation = std::move(reservation);
        } catch (const std::bad_alloc&) { throw Exhausted{}; }
    } else storage = std::make_shared<Storage>();
    if (!shared) {
        storage->owned.resize(size);
        fill(storage->owned);
        Frame result;
        result.data_ = std::move(storage);
        return result;
    }
    // Write into the final mapping. Never publish a writable alias.
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    };
    auto start = times ? Clock::now() : Clock::time_point{};
    storage->size = size;
    storage->fd = ::memfd_create("axon-frame", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    check(storage->fd, "memfd_create");
    check(::fallocate(storage->fd, 0, 0, static_cast<off_t>(size)), "fallocate");
    storage->map(PROT_READ | PROT_WRITE);
    if (times) times->mapping = elapsed(start);
    fill({static_cast<std::byte*>(storage->mapping), size});
    if (times) start = Clock::now();
    check(::munmap(storage->mapping, size), "munmap");
    storage->mapping = MAP_FAILED;
    check(::fcntl(storage->fd, F_ADD_SEALS,
                  F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL), "seal");
    storage->map(PROT_READ);
    if (times) times->sealing = elapsed(start);
    Frame result;
    result.data_ = std::move(storage);
    return result;
}

Bytes Frame::bytes() const & noexcept {
    if (!data_) return pooled_.bytes();
    if (data_->fd < 0) return data_->owned;
    return {static_cast<const std::byte*>(data_->mapping), data_->size};
}
int Frame::descriptor() const noexcept { return data_ ? data_->fd : -1; }
}  // namespace axon::bulk
