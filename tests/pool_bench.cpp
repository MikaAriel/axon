// Single-threaded Frame benchmark. Replace global new only in this executable
// so --check also catches metadata allocations and over-aligned payloads.
#include <axon/memory.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace {
thread_local std::size_t new_calls = 0;
thread_local bool fail_next_aligned = false;

// Both malloc and posix_memalign return storage released by free.
[[gnu::noinline]] void release(void* p) noexcept { std::free(p); }
}

void* operator new(std::size_t n) {
    ++new_calls;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new(std::size_t n, std::align_val_t alignment) {
    ++new_calls;
    if (std::exchange(fail_next_aligned, false)) throw std::bad_alloc{};
    void* p = nullptr;
    const auto a = std::max(sizeof(void*), static_cast<std::size_t>(alignment));
    if (::posix_memalign(&p, a, n ? n : 1) == 0) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }

void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release(p); }

namespace {
using axon::bulk::Frame;
using axon::bulk::Producer;
using axon::memory::Pool;
constexpr std::size_t burst = 8;

void require(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "pool_bench: " << message << '\n';
        std::exit(1);
    }
}

void check_failed_growth() {
    Pool lazy{{1024, 0, 1}};
    // Fail payload allocation after the slab has already allocated metadata.
    fail_next_aligned = true;
    const auto failed = lazy.try_acquire(1024);
    const auto s = lazy.stats();
    require(!fail_next_aligned && !failed && failed.error() == axon::status::internal &&
            s.misses == 1 && !s.growths && !s.reserved_bytes && !s.in_use_blocks,
            "failed growth leaked capacity or returned the wrong status");
    require(lazy.try_acquire(1024).has_value(), "growth failed after retry");
    const auto retry = lazy.stats();
    require(retry.growths == 1 && retry.reserved_bytes == 1024 && !retry.in_use_blocks,
            "wrong accounting after growth retry");
}

// Compare two fully initialized frames with identical contents. The baseline
// includes zeroing and producer dispatch. Verify all bytes outside the timer.
void compare_copy(bool smoke) {
    constexpr std::size_t maximum = 4u << 20;
    if (!smoke) std::cout << "bytes,window,trial,method,batches,elapsed_ns,new_calls\n";
    const std::size_t limit = smoke ? 65536 : maximum;
    std::vector<std::byte> pattern(limit);
    for (std::size_t i = 0; i < limit; ++i) pattern[i] = std::byte((i * 17 + i / 127) & 255);
    for (std::size_t window : {1u, 8u}) {
        Pool pool{{limit, window, window}};
        std::array<Frame, burst> frames;
        std::uint32_t seq{};
        for (std::size_t n : {1024u, 65536u, 1048576u, 4194304u}) {
            if (n > limit) break;
            auto body = std::span<const std::byte>(pattern).first(n - sizeof(seq));
            const auto batches = smoke ? 1 : std::max<std::size_t>(1, (8u << 20) / n / window);
            for (int trial = smoke ? 0 : -4; trial < (smoke ? 1 : 30); ++trial) {
                for (int step = 0; step < 2; ++step) {
                    const bool direct = (trial + step) % 2 == 0;
                    auto elapsed = std::chrono::nanoseconds::zero();
                    const auto initial = new_calls;
                    for (std::size_t k = 0; k < batches; ++k) {
                        const auto start = std::chrono::steady_clock::now();
                        for (std::size_t i = 0; i < window; ++i) {
                            ++seq;
                            auto header = std::as_bytes(std::span(&seq, 1));
                            if (direct) frames[i] = pool.copy_body(header, body).value();
                            else frames[i] = pool.try_frame(n, [&](auto dest) {
                                std::memcpy(dest.data(), &seq, sizeof(seq));
                                std::memcpy(dest.data() + sizeof(seq), body.data(), body.size());
                            }).value();
                        }
                        elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - start);
                        for (std::size_t i = 0; i < window; ++i) {
                            const auto bytes = frames[i].bytes();
                            const std::uint32_t expected = seq - window + 1 + i;
                            require(bytes.size() == n && !std::memcmp(bytes.data(), &expected, sizeof(seq)) &&
                                    !std::memcmp(bytes.data() + sizeof(seq), body.data(), body.size()),
                                    "whole frame contents");
                            frames[i] = {};
                        }
                    }
                    const auto calls = new_calls - initial;
                    require(!direct || !calls, "new on fixed copy path");
                    if (!smoke && trial >= 0)
                        std::cout << n << ',' << window << ',' << trial << ',' << (direct ? "copy" : "fill")
                                  << ',' << batches << ',' << elapsed.count() << ',' << calls << '\n';
                }
            }
        }
        auto s = pool.stats();
        require(!s.in_use_blocks && !s.growths && !s.misses, "copy pool accounting");
    }
}

Frame make_frame(const Pool* pool, std::size_t n, const Producer& fill) {
    if (pool) {
        auto result = pool->try_frame(n, fill);
        require(result.has_value(), "fixed pool exhausted");
        return std::move(*result);
    }
    std::vector<std::byte> bytes(n);
    fill(bytes);
    return Frame(std::move(bytes));
}

void sample(Pool& pool, bool pooled, std::size_t n, unsigned launch,
            unsigned repeat, unsigned position) {
    const bool check = launch == 0;
    const auto count = check ? 4 * burst : (16u << 20) / n;
    std::size_t sequence = 0;
    const Producer fill = [&](std::span<std::byte> bytes) {
        if (check)
            require(std::ranges::all_of(bytes, [](auto b) { return b == std::byte{}; }),
                    "producer received stale data");
        // Write alternate halves on successive bursts. Unwritten bytes must stay zero.
        const auto start = sequence / burst % 2 * (bytes.size() / 2);
        std::fill_n(bytes.data() + start, bytes.size() / 2, std::byte(1 + sequence % 255));
        ++sequence;
    };
    const auto before = pool.stats();
    std::uint64_t checksum = 0;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto initial_calls = new_calls;
    for (std::size_t first = 0; first < count; first += burst) {
        std::array<Frame, burst> retained;
        for (auto& slot : retained) {
            const auto original = make_frame(pooled ? &pool : nullptr, n, fill);
            const auto copy = original;
            slot = copy;
        }  // Drop both earlier handles before reading the retained copies.
        for (const auto& frame : retained) {
            const auto bytes = frame.bytes();
            require(bytes.size() == n, "wrong frame size");
            for (std::size_t j = 0; j < n; j += 64)
                checksum += std::to_integer<unsigned>(bytes[j]);
        }
    }
    const auto calls = new_calls - initial_calls;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
    std::uint64_t expected = 0;
    for (std::size_t i = 0; i < count; ++i) expected += (1 + i % 255) * (n / 128);
    require(sequence == count && checksum == expected, "frame checksum mismatch");
    const auto after = pool.stats();
    require(after.hits == before.hits + (pooled ? count : 0) && !after.in_use_blocks &&
            after.growths == before.growths && after.misses == before.misses &&
            after.reserved_bytes == before.reserved_bytes, "unexpected pool usage");
    require(pooled ? calls == 0 : calls >= count,
            pooled ? "new on fixed pool path" : "stock allocation control failed");
    if (!check && repeat)
        std::cout << launch << ',' << repeat << ',' << position << ','
                  << (pooled ? "pool" : "stock") << ',' << n << ',' << count << ','
                  << ns.count() << ',' << calls << ',' << checksum << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    const std::string_view arg = argc == 2 ? argv[1] : "";
    Pool pool{{1024, burst, burst}, {65536, burst, burst}};
    if (arg == "--check") {
        const auto initial = new_calls;
        constexpr std::align_val_t alignment{64};
        void* probe = ::operator new[](64, alignment);
        ::operator delete[](probe, alignment);
        require(new_calls == initial + 1, "aligned allocation control failed");
        check_failed_growth();
        compare_copy(true);
        const auto before = new_calls;
        {
            auto object = pool.try_make<std::uint64_t>(123).value();
            axon::memory::Arena arena(pool.try_acquire(512).value());
            std::pmr::vector<std::uint64_t> values(arena.resource());
            values.resize(32, *object);
            require(values.back() == 123, "typed lease or arena contents");
        }
        require(new_calls == before && pool.stats().in_use_blocks == 0, "object/arena heap allocation");
        for (const auto n : {1024u, 65536u}) {
            sample(pool, true, n, 0, 0, 0);
            sample(pool, false, n, 0, 0, 0);
        }
        return 0;
    }
    if (arg == "--copy") {
        compare_copy(false);
        return 0;
    }
    if (arg != "1" && arg != "2" && arg != "3") {
        std::cerr << "usage: pool_bench --check | --copy | 1 | 2 | 3\n";
        return 2;
    }
    const unsigned launch = arg.front() - '0';
    std::cout << "launch,repeat,position,case,bytes,frames,elapsed_ns,new_calls,checksum\n";
    // One warmup per case. Each size and each implementation goes first 15 times.
    for (unsigned r = 0; r <= 30; ++r) {
        const unsigned reverse = (r + launch) % 2;
        const unsigned swap = (((r + 1) / 2 + launch) % 2) ^ (r % 2);
        for (unsigned pos = 0; pos < 4; ++pos) {
            const unsigned index = pos ^ (2 * swap) ^ reverse;
            sample(pool, index % 2, index < 2 ? 1024 : 65536, launch, r, pos + 1);
        }
    }
}
