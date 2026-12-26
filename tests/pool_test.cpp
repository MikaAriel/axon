#include <axon/memory.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using axon::bulk::Frame;
using axon::memory::Buffer;
using axon::memory::Pool;
using axon::memory::SizeClass;
using axon::status;
using std::byte;

static_assert(!std::is_copy_constructible_v<Buffer> && !std::is_copy_assignable_v<Buffer>);
static_assert(std::is_move_constructible_v<Buffer> && std::is_move_assignable_v<Buffer>);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check_fresh(std::span<byte> bytes, std::size_t requested) {
    check(bytes.size() == requested && bytes.data(), "wrong writable extent");
    check(reinterpret_cast<std::uintptr_t>(bytes.data()) % 64 == 0, "unaligned block");
    check(std::ranges::all_of(bytes, [](byte b) { return b == byte{}; }), "stale data in lease");
}

void invalid_classes() {
    const auto reject = [](std::initializer_list<SizeClass> list) {
        const std::span<const SizeClass> classes(list);
        try {
            axon::memory::validate_pool(classes);
            throw std::runtime_error("invalid pool configuration accepted");
        } catch (const std::invalid_argument&) {}
        try {
            Pool pool(classes);
            throw std::runtime_error("constructor skipped validation");
        } catch (const std::invalid_argument&) {}
    };
    reject({});
    reject({{0, 0, 1}});
    reject({{65, 0, 1}});
    reject({{64, 0, 0}});
    reject({{64, 2, 1}});
    reject({{64, 0, 1}, {64, 1, 1}});
    reject({{128, 0, 1}, {64, 0, 1}});
    constexpr std::size_t max = std::numeric_limits<std::ptrdiff_t>::max();
    reject({{max + 1, 0, 1}});
    reject({{64, 0, std::numeric_limits<std::size_t>::max() / 64 + 1}});
    // Each product fits separately, but the sum exceeds PTRDIFF_MAX.
    reject({{64, 0, max / 128 + 1}, {128, 0, max / 256 + 1}});
}

void sizes_and_stats() {
    const Pool pool{{64, 2, 2}, {256, 0, 2}};
    const auto copy = pool;
    bool called = false;
    auto producer = [&](auto) { called = true; };
    for (std::size_t size : {0U, 257U}) {
        check(pool.try_acquire(size) == std::unexpected(status::invalid), "invalid buffer size");
        check(pool.try_frame(size, producer) == std::unexpected(status::invalid), "invalid frame size");
    }
    check(pool.try_frame(1, {}) == std::unexpected(status::invalid), "accepted empty producer");
    auto s = copy.stats();
    check(s.limit_bytes == 640 && s.reserved_bytes == 128 && !s.in_use_bytes && !s.in_use_blocks &&
          !s.peak_bytes && !s.hits && !s.misses && !s.growths, "incorrect initial accounting");
    {
        auto small = pool.try_acquire(1).value();
        auto edge = copy.try_acquire(64).value();
        check_fresh(small.bytes(), 1);
        check_fresh(edge.bytes(), 64);
        check(small.capacity() == 64 && edge.capacity() == 64 && small.bytes().data() != edge.bytes().data(),
              "wrong smallest class or duplicate lease");
        check(copy.try_acquire(32) == std::unexpected(status::busy), "borrowed larger class");
        check(pool.try_frame(64, producer) == std::unexpected(status::busy), "overcommitted small frame");
        check(!called, "producer called on rejected request");
        auto larger = pool.try_acquire(65).value();
        auto largest = copy.try_acquire(256).value();
        check_fresh(larger.bytes(), 65);
        check_fresh(largest.bytes(), 256);
        check(larger.capacity() == 256 && largest.capacity() == 256 &&
              larger.bytes().data() != largest.bytes().data(), "wrong lazy class or duplicate lease");
        check(pool.try_acquire(256) == std::unexpected(status::busy), "exceeded class limit");
        s = pool.stats();
        check(s.reserved_bytes == 640 && s.in_use_bytes == 640 && s.in_use_blocks == 4 &&
              s.peak_bytes == 640 && s.hits == 2 && s.growths == 2 && s.misses == 3,
              "incorrect allocation accounting");
    }
    s = copy.stats();
    check(!s.in_use_bytes && !s.in_use_blocks && s.reserved_bytes == 640 && s.peak_bytes == 640,
          "returned leases lost reservation or peak");
}

void moves_and_reuse() {
    const std::array classes{SizeClass{64, 2, 2}};
    axon::memory::validate_pool(classes);
    const Pool pool(classes);
    byte* last;
    {
        auto first = pool.try_acquire(64).value();
        last = first.bytes().data();
        std::ranges::fill(first.bytes(), byte{42});
        auto second = pool.try_acquire(64).value();
        auto moved = std::move(first);
        second = std::move(moved);
        check(second.bytes().data() == last && second.bytes().back() == byte{42}, "move lost payload");
        check(pool.stats().in_use_blocks == 1, "move assignment leaked the old lease");
    }
    {
        auto tiny = pool.try_acquire(1).value();
        check(tiny.bytes().data() == last, "free list is not LIFO");
        check_fresh(tiny.bytes(), 1);
        tiny.bytes()[0] = byte{73};
    }
    auto full = pool.try_acquire(64).value();
    check(full.bytes().data() == last, "lost reused block");
    check_fresh(full.bytes(), 64);
    check(pool.stats().in_use_blocks == 1, "moved-from destructor released a lease twice");
}

void frame_lifetime() {
    const Pool pool{{64, 1, 1}};
    struct Interrupted {};
    try {
        (void)pool.try_frame(64, [](auto dst) {
            std::ranges::fill(dst, byte{42});
            throw Interrupted{};
        });
        throw std::runtime_error("producer failure ignored");
    } catch (Interrupted) {}
    check(!pool.stats().in_use_blocks, "throwing producer retained a block");

    Frame copy;
    byte* written = nullptr;
    {
        auto frame = pool.try_frame(19, [&](auto dst) {
            check_fresh(dst, 19);
            // A producer can inspect its pool without deadlocking or reclaiming itself.
            check(pool.stats().in_use_blocks == 1 && pool.try_acquire(1) == std::unexpected(status::busy),
                  "producer ran without an exclusive lease");
            written = dst.data();
            dst.back() = byte{99};
        }).value();
        copy = frame;
        check(copy.bytes().size() == 19 && copy.bytes().data() == written, "frame copied or padded payload");
    }
    check(copy.bytes().back() == byte{99} && pool.try_acquire(1) == std::unexpected(status::busy),
          "frame copy failed to hold lease");
    try {
        (void)copy.duplicate_fd();
        throw std::runtime_error("pooled frame exported a descriptor");
    } catch (const std::logic_error&) {}
    std::jthread reader([last = std::move(copy)]() mutable {
        check(last.bytes().back() == byte{99}, "cross-thread frame contents");
        last = Frame{};
    });
    reader.join();
    auto next = pool.try_acquire(64).value();
    check(next.bytes().data() == written, "last frame did not return the same block");
    check_fresh(next.bytes(), 64);
}

void outlive_pool() {
    auto buffer = Pool{{64, 0, 1}}.try_acquire(42).value();
    auto frame = Pool{{64, 1, 1}}.try_frame(17, [](auto dst) { dst.back() = byte{61}; }).value();
    check_fresh(buffer.bytes(), 42);
    buffer.bytes().back() = byte{8};
    const auto* address = buffer.bytes().data();
    const auto frozen = std::move(buffer).freeze();
    check(buffer.bytes().empty() && !buffer.capacity(), "freeze retained writable access");
    check(frozen.bytes().data() == address && frozen.bytes().size() == 42, "freeze reallocated or resized");
    check(frame.bytes().back() == byte{61} && frozen.bytes().back() == byte{8}, "lease lost its owner");

    Frame published;
    std::jthread worker([&] {
        thread_local Pool local{{64, 1, 1}};
        published = local.try_frame(1, [](auto dst) { dst.front() = byte{17}; }).value();
    });
    worker.join();
    check(published.bytes().front() == byte{17}, "owner thread exit reclaimed a live frame");
}

void objects_and_arena() {
    struct Failure {};
    struct alignas(64) Item {
        int& destroyed;
        int id;
        Item(int& counter, int n) : destroyed(counter), id(n) { if (!n) throw Failure{}; }
        Item(const Item&) = delete;
        ~Item() { ++destroyed; }
    };
    Pool pool{{64, 2, 2}, {1024, 1, 1}};
    int destroyed = 0;
    try {
        (void)pool.try_make<Item>(destroyed, 0);
        throw std::runtime_error("constructor error suppressed");
    } catch (const Failure&) {}
    check(!pool.stats().in_use_blocks && !destroyed, "failed constructor leaked or destroyed object");
    {
        auto a = pool.try_make<Item>(destroyed, 1).value();
        auto b = pool.try_make<Item>(destroyed, 2).value();
        auto* ptr = a.get();
        check(pool.try_make<Item>(destroyed, 3) == std::unexpected(status::busy), "overcommitted objects");
        b = std::move(a);
        check(!a.get() && b.get() == ptr && b->id == 1 && destroyed == 1, "moved object or lost destructor");
        check(pool.stats().in_use_blocks == 1, "old object block still in use");
    }
    check(destroyed == 2 && !pool.stats().in_use_blocks, "object destructor count");
    {
        auto lease = pool.try_acquire(256).value();
        auto* base = lease.bytes().data();
        axon::memory::Arena arena(std::move(lease));
        for (int pass = 0; pass < 2; ++pass) {
            {
                std::pmr::vector<std::uint32_t> v(arena.resource());
                v.resize(64, 123);
                check(static_cast<void*>(v.data()) == base && v.back() == 123, "arena storage not reused");
                try {
                    (void)arena.resource()->allocate(1);
                    throw std::runtime_error("arena exceeded requested size");
                } catch (const std::bad_alloc&) {}
            }
            arena.reset();
        }
        check(pool.try_acquire(256) == std::unexpected(status::busy), "arena lost backing storage");
    }
    check(!pool.stats().in_use_blocks, "arena retained a block");
}

void concurrent_returns() {
    constexpr std::size_t workers = 4, rounds = 32;
    const Pool pool{{64, 1, 1}, {128, 1, workers}};
    auto published = pool.try_frame(1, [](auto dst) { dst.front() = byte{95}; }).value();
    std::array<std::optional<Buffer>, workers> slots;
    std::barrier phase(workers);
    std::array<std::jthread, workers> threads;
    for (std::size_t i = 0; i < workers; ++i) {
        threads[i] = std::jthread([pool, &phase, &slots, &published, i] {
            for (std::size_t round = 0; round < rounds; ++round) {
                const auto reader = published;
                auto& own = slots[i].emplace(pool.try_acquire(65).value());
                check_fresh(own.bytes(), 65);
                std::ranges::fill(own.bytes(), static_cast<byte>(i + 1));
                phase.arrive_and_wait();  // Every block is held before any can be returned.
                check(reader.bytes().front() == byte{95}, "concurrent copy lost published data");
                const auto next = (i + 1) % workers;
                auto& other = slots[next];
                check(std::ranges::all_of(other->bytes(), [next](byte b) { return b == static_cast<byte>(next + 1); }),
                      "simultaneous leases overlap");
                other.reset();
                phase.arrive_and_wait();  // No slot may be refilled while a reader owns it.
            }
        });
    }
    for (auto& thread : threads) thread.join();
    check(pool.stats().in_use_blocks == 1, "lost final reference while dropping frame copies");
    published = Frame{};
    const auto s = pool.stats();
    check(!s.in_use_blocks && !s.in_use_bytes && s.reserved_bytes == 64 + 128 * workers &&
          s.peak_bytes == s.limit_bytes && !s.misses && s.growths == workers - 1 &&
          s.hits + s.growths == 1 + rounds * workers, "lost cross-thread lease or statistics");
}
}  // namespace

int main() {
    invalid_classes();
    sizes_and_stats();
    moves_and_reuse();
    frame_lifetime();
    outlive_pool();
    objects_and_arena();
    concurrent_returns();
}
