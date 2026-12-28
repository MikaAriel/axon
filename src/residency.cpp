#include <axon/residency.hpp>
#include "cuda_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace axon::hetero {
namespace {
using std::size_t;

std::uint64_t next_id() {
    static std::atomic<std::uint64_t> next{1};
    auto id = next.load(std::memory_order_relaxed);
    do {
        if (id == UINT64_MAX) throw std::overflow_error("resident IDs exhausted");
    } while (!next.compare_exchange_weak(id, id + 1, std::memory_order_relaxed));
    return id;
}

std::uintptr_t address(const void* p) { return reinterpret_cast<std::uintptr_t>(p); }
void check_range(const void* p, size_t bytes) {
    if (!p || !bytes || address(p) > UINTPTR_MAX - bytes)
        throw std::invalid_argument("invalid resident memory range");
}
bool overlaps(const void* a, size_t n, const void* b, size_t m) {
    return address(a) < address(b) + m && address(b) < address(a) + n;
}
unsigned lane(bool bulk) { return 1u << bulk; }

struct ResidentStorage {
    memory::Reservation cpu, device, pinned, physical;
    std::shared_ptr<detail::CudaEngine> engine;
    std::shared_ptr<void> host, gpu;
};
struct Range { size_t begin, end; };

template<class T> T& active(const std::shared_ptr<T>& p) {
    if (!p) throw std::logic_error("inactive resident or lease");
    return *p;
}
} // namespace

struct Resident::State {
    std::mutex mutex;
    ResidentInfo info;
    ResidencyStats stats;
    std::unique_ptr<ResidentStorage> storage;
    // Ordered, disjoint intervals for which only the last writer is current.
    std::vector<Range> dirty;

    ~State() {
        // A failed drain leaves both DMA endpoints, the engine and their
        // reservations quarantined for the lifetime of the process.
        if (info.location == Location::quarantined) (void)storage.release();
    }

    void validate(ResidentKey expected, bool releasing = false) const {
        if (!storage || expected != info.key)
            throw std::logic_error("released or stale resident key");
        if (info.failed && (!releasing || info.location == Location::quarantined))
            throw std::runtime_error("resident unusable after failure");
        if (info.writing) throw std::logic_error("resident writer active");
    }

    std::unique_lock<std::mutex> exclusive(ResidentKey expected, bool releasing = false) {
        std::unique_lock guard(mutex, std::try_to_lock);
        if (!guard || info.readers) throw std::logic_error("resident busy");
        validate(expected, releasing);
        return guard;
    }

    void check_patch(size_t offset, size_t bytes) const {
        const auto width = info.precision / 8;
        if (!bytes || offset % width || bytes % width ||
            offset > info.bytes || bytes > info.bytes - offset)
            throw std::invalid_argument("invalid resident update range");
        if (info.key.version == UINT64_MAX) throw std::overflow_error("resident version exhausted");
    }

    void external_host(const void* p, size_t bytes) const {
        check_range(p, bytes);
        if (overlaps(storage->host.get(), info.bytes, p, bytes) ||
            (storage->engine && (overlaps(storage->gpu.get(), info.bytes, p, bytes) ||
                                 storage->engine->owns(p, bytes))))
            throw std::invalid_argument("expected disjoint host storage");
    }

    void mark(size_t offset, size_t bytes) {
        if (!storage->engine) return;
        const auto end = offset + bytes;
        auto first = std::lower_bound(dirty.begin(), dirty.end(), offset,
            [](Range r, size_t pos) { return r.end < pos; });
        if (first == dirty.end() || first->begin > end) {
            dirty.insert(first, {offset, end});
            return;
        }
        first->begin = std::min(first->begin, offset);
        first->end = std::max(first->end, end);
        auto next = first + 1;
        while (next != dirty.end() && next->begin <= end) {
            first->end = std::max(first->end, next->end);
            ++next;
        }
        dirty.erase(first + 1, next);
    }

    void synchronize(bool bulk, bool host_exchange = false) {
        ++stats.synchronizations;
        if (host_exchange) storage->engine->finish_exchange(bulk);
        else storage->engine->synchronize(bulk);
    }

    // A failure may follow a partial submission. Always try to drain all
    // affected lanes before dropping any lease, preserving the first error.
    void fenced(unsigned lanes, auto submit, bool host_exchange = false) {
        try {
            submit();
            for (bool bulk : {false, true})
                if (lanes & lane(bulk)) synchronize(bulk, host_exchange);
        } catch (...) {
            info.failed = true;
            for (bool bulk : {false, true}) if (lanes & lane(bulk)) {
                try { synchronize(bulk); }
                catch (...) { info.location = Location::quarantined; }
            }
            throw;
        }
    }

    void transfer(Owner from, bool bulk, bool full = false) {
        if (!full && (dirty.empty() || info.owner != from)) return;
        const bool upload = from == Owner::cpu;
        auto* host = static_cast<std::byte*>(storage->host.get());
        auto* gpu = static_cast<std::byte*>(storage->gpu.get());
        size_t bytes{};
        auto copy = [&](Range r) {
            auto* dst = (upload ? gpu : host) + r.begin;
            auto* src = (upload ? host : gpu) + r.begin;
            const auto kind = upload ? detail::Transfer::h2d : detail::Transfer::d2h;
            storage->engine->copy(dst, src, r.end - r.begin, kind, bulk);
            bytes += r.end - r.begin;
        };
        fenced(lane(bulk), [&] {
            if (full) copy({0, info.bytes});
            else for (auto r : dirty) copy(r);
        });
        (upload ? stats.h2d_bytes : stats.d2h_bytes) += bytes;
        dirty.clear();
    }
};

Resident::Resident(size_t rows, size_t cols, std::uint32_t precision,
                   std::span<const std::byte> snapshot,
                   std::shared_ptr<detail::CudaEngine> engine, MemoryLimits limits,
                   std::shared_ptr<ResidencyBudget> shared)
    : state_(std::make_shared<State>()) {
    if (!rows || !cols || (precision != 32 && precision != 64))
        throw std::invalid_argument("expected nonempty FP32 or FP64 resident");
    const size_t width = precision / 8;
    if (rows > PTRDIFF_MAX / width / cols) throw std::overflow_error("resident extent overflow");
    const size_t bytes = rows * cols * width, device = engine ? bytes : 0;
    if (snapshot.size() != bytes) throw std::invalid_argument("resident snapshot size mismatch");
    check_range(snapshot.data(), bytes);
    if (bytes > limits.cpu_bytes || device > limits.device_bytes ||
        device > limits.pinned_bytes || bytes + device > limits.physical_bytes)
        throw std::bad_alloc{};

    auto& s = *state_;
    s.info = {{next_id(), 1, 1}, rows, cols, bytes, precision,
              engine ? Location::mirrored : Location::cpu, Owner::cpu};
    s.storage = std::make_unique<ResidentStorage>();
    auto& mem = *s.storage;
    if (shared) {
        mem.cpu = shared->cpu.reserve(bytes);
        mem.device = shared->device.reserve(device);
        mem.pinned = shared->pinned.reserve(device);
        mem.physical = shared->physical.reserve(bytes + device);
    }
    s.stats.cpu_bytes = bytes;
    s.stats.pinned_bytes = s.stats.device_bytes = device;
    s.stats.physical_bytes = bytes + device;
    if (engine) {
        mem.engine = std::move(engine);
        mem.host = mem.engine->allocate(bytes, true);
        mem.gpu = mem.engine->allocate(bytes, false);
        check_range(mem.host.get(), bytes);
        check_range(mem.gpu.get(), bytes);
        if (address(mem.host.get()) % width || address(mem.gpu.get()) % width ||
            overlaps(mem.host.get(), bytes, mem.gpu.get(), bytes) ||
            !mem.engine->owns(mem.gpu.get(), bytes) || mem.engine->owns(mem.host.get(), bytes))
            throw std::runtime_error("invalid CUDA resident allocation");
        s.stats.allocations = 2;
    } else {
        mem.host = std::make_shared_for_overwrite<std::byte[]>(bytes);
        s.stats.allocations = 1;
    }
    s.external_host(snapshot.data(), bytes);
    std::memcpy(mem.host.get(), snapshot.data(), bytes);
    s.stats.local_bytes = bytes;
    if (mem.engine) s.transfer(Owner::cpu, false, true);
}

Resident::State& Resident::get() const { return active(state_); }

ResidentKey Resident::key() const {
    auto& s = get();
    std::lock_guard guard(s.mutex);
    return s.info.key;
}
ResidentInfo Resident::info() const {
    auto& s = get();
    std::lock_guard guard(s.mutex);
    auto result = s.info;
    for (auto r : s.dirty) result.dirty_bytes += r.end - r.begin;
    return result;
}
ResidencyStats Resident::stats() const {
    auto& s = get();
    std::lock_guard guard(s.mutex);
    return s.stats;
}

Resident::Read::Read(std::shared_ptr<State> s) : state_(std::move(s)) {
    if (state_->info.readers == SIZE_MAX) throw std::overflow_error("resident reader limit");
    ++state_->info.readers;
}
Resident::Read Resident::read() const {
    auto& s = get();
    std::lock_guard guard(s.mutex);
    s.validate(s.info.key);
    return Read(state_);
}
Resident::Read Resident::read(ResidentKey expected) const {
    auto& s = get();
    std::lock_guard guard(s.mutex);
    s.validate(expected);
    return Read(state_);
}

Resident::Read::Read(Read&&) noexcept = default;
Resident::Read::~Read() {
    try { finish(); } catch (...) {} // Failed state is recorded even on unwinding.
}
ResidentKey Resident::Read::key() const {
    auto& s = active(state_);
    std::lock_guard guard(s.mutex);
    return s.info.key;
}
const void* Resident::Read::host() const {
    auto& s = active(state_);
    std::lock_guard guard(s.mutex);
    s.validate(s.info.key);
    s.transfer(Owner::device, false);
    return s.storage->host.get();
}
const void* Resident::Read::device(bool bulk) const {
    auto& s = active(state_);
    std::lock_guard guard(s.mutex);
    s.validate(s.info.key);
    if (!s.storage->engine) throw std::logic_error("resident has no device mirror");
    s.transfer(Owner::cpu, bulk);
    lanes_ |= lane(bulk);
    return s.storage->gpu.get();
}
void Resident::Read::finish(bool host_exchange) {
    if (!state_) return;
    auto s = std::move(state_);
    std::lock_guard guard(s->mutex);
    --s->info.readers;
    if (lanes_) s->fenced(lanes_, [] {}, host_exchange);
}

ResidentKey Resident::update(ResidentKey expected, size_t offset, std::span<const std::byte> patch) {
    auto& s = get();
    auto guard = s.exclusive(expected);
    s.check_patch(offset, patch.size());
    s.external_host(patch.data(), patch.size());
    s.transfer(Owner::device, false);
    s.mark(offset, patch.size());
    std::memcpy(static_cast<std::byte*>(s.storage->host.get()) + offset, patch.data(), patch.size());
    s.stats.local_bytes += patch.size();
    s.info.owner = Owner::cpu;
    ++s.info.key.version;
    return s.info.key;
}

Resident::DeviceWrite Resident::write_device(ResidentKey expected, size_t offset, size_t bytes, bool bulk) {
    auto& s = get();
    auto guard = s.exclusive(expected);
    if (!s.storage->engine) throw std::logic_error("resident has no device mirror");
    s.check_patch(offset, bytes);
    s.transfer(Owner::cpu, bulk);
    s.mark(offset, bytes); // complete all potentially throwing bookkeeping before handing out storage
    s.info.writing = true;
    return DeviceWrite(state_, offset, bulk);
}
Resident::DeviceWrite::DeviceWrite(std::shared_ptr<State> s, size_t offset, bool bulk)
    : state_(std::move(s)), offset_(offset), bulk_(bulk) {}
Resident::DeviceWrite::DeviceWrite(DeviceWrite&&) noexcept = default;
Resident::DeviceWrite::~DeviceWrite() {
    if (state_) try { close(false); } catch (...) {}
}
void* Resident::DeviceWrite::data() const {
    return static_cast<std::byte*>(active(state_).storage->gpu.get()) + offset_;
}
ResidentKey Resident::DeviceWrite::close(bool publish) {
    auto s = std::move(state_);
    std::lock_guard guard(active(s).mutex);
    s->info.writing = false;
    s->fenced(lane(bulk_), [] {});
    if (publish) {
        ++s->info.key.version;
        s->info.owner = Owner::device;
    } else {
        s->info.failed = true;
    }
    return s->info.key;
}
ResidentKey Resident::DeviceWrite::commit() { return close(true); }

void Resident::readback(ResidentKey expected, std::span<std::byte> destination) {
    auto& s = get();
    auto guard = s.exclusive(expected);
    if (destination.size() != s.info.bytes)
        throw std::invalid_argument("resident readback size mismatch");
    s.external_host(destination.data(), destination.size());
    if (s.storage->engine) {
        s.transfer(Owner::cpu, false);
        s.transfer(Owner::device, false, true);
    }
    std::memcpy(destination.data(), s.storage->host.get(), destination.size());
    s.stats.local_bytes += destination.size();
}

void Resident::release(ResidentKey expected) {
    auto& s = get();
    auto guard = s.exclusive(expected, true);
    s.storage.reset();
    s.dirty.clear();
    s.stats.cpu_bytes = s.stats.device_bytes = s.stats.pinned_bytes = s.stats.physical_bytes = 0;
    s.info.location = Location::released;
    ++s.info.key.generation;
}

} // namespace axon::hetero
