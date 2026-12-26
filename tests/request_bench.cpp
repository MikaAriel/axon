// Count global C++ new calls across both threads, after all setup and warmup.
#include <axon/net/peer.hpp>
#include <axon/task/thread.hpp>
#include <axon/task/channel.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
std::atomic<std::size_t> new_calls{0};
}

#ifndef AXON_REQUEST_TIMING_ONLY
namespace {

// Both malloc and posix_memalign return storage released by free.
[[gnu::noinline]] void release(void* p) noexcept { std::free(p); }
}

void* operator new(std::size_t n) {
    new_calls.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new(std::size_t n, std::align_val_t alignment) {
    new_calls.fetch_add(1, std::memory_order_relaxed);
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

#endif

namespace {
using namespace axon::bulk;
using Clock = axon::clock;
constexpr unsigned depth = 8;

struct Sample {
    std::uint64_t ns;
    std::size_t calls;
};

Sample run(Peer& peer, unsigned rounds) {
    const Producer fill = [](auto out) { out.front() = std::byte{31}; };
    std::array<Pending, depth> batch;
    const auto before = new_calls.load();
    const auto start = Clock::now();
    for (unsigned i = 0; i < rounds; ++i) {
        for (auto& result : batch) {
            auto frame = peer.prepare(1024, fill);
            result = peer.ask({Clock::now() + std::chrono::seconds(5)}, std::move(frame)).value();
        }
        for (auto& result : batch) {
            auto ack = result.get();
            if (!ack || ack->reply != 31 || ack->bytes != 1024) throw std::runtime_error("bad receipt");
        }
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
    return {static_cast<std::uint64_t>(elapsed.count()), new_calls.load() - before};
}

void check_queue() {
    axon::task::channel<unsigned> ring(7, 7);
    const auto before = new_calls.load();
    for (unsigned i = 0; i < 1000; ++i) {
        for (unsigned n = 0; n < 7; ++n) ring.try_send(unsigned(n), 1).value();
        for (unsigned n = 0; n < 7; ++n)
            if (ring.receive({Clock::now() + std::chrono::seconds(1)}).value() != n)
                throw std::runtime_error("queue order changed");
    }
    if (new_calls.load() != before) throw std::runtime_error("queue allocated after setup");
}
}  // namespace

int main(int argc, char** argv) try {
    const bool check = argc == 2 && std::string_view(argv[1]) == "--check";
    if (!check && argc != 1) return 2;
    check_queue();
    const auto cpus = axon::task::allowed_cpus();
    const Handler handler = [](axon::context, Bytes b) { return std::to_integer<unsigned>(b.front()); };
    Config c{.target = "test", .peer_cpu = cpus.back(), .queue_slots = depth};
    Peer heap(c, handler);
    c.frame_pool = {{1024, depth, depth}};
    Peer frames(c, handler);
    // One extra slot covers the worker dropping the last published promise.
    c.request_slots = depth + 1;
    Peer requests(c, handler);
    c.local_frame_pool = true;
    Peer local(c, handler);
    axon::task::pin_current_thread(cpus.front());

    const std::array peers{&heap, &frames, &requests, &local};
    constexpr std::array names{"heap", "frames", "requests", "local"};
    for (auto* peer : peers) (void)run(*peer, 4);
    std::cout << "sample,order,case,operations,total_ns,new_calls,remote_returns,return_batches\n";
    const unsigned rounds = check ? 8 : 64;
    for (unsigned i = 0; i < (check ? 1u : 20u); ++i) {
        for (unsigned j = 0; j < peers.size(); ++j) {
            const auto id = (i + j) % peers.size();
            auto& peer = *peers[id];
            const auto pre = peer.frame_pool_stats().value_or(axon::memory::PoolStats{});
            const auto result = run(peer, rounds);
            const auto post = peer.frame_pool_stats().value_or(axon::memory::PoolStats{});
            std::cout << i + 1 << ',' << j + 1 << ',' << names[id] << ',' << rounds * depth << ','
                      << result.ns << ','
#ifndef AXON_REQUEST_TIMING_ONLY
                      << result.calls
#endif
                      << ',' << post.remote_returns - pre.remote_returns
                      << ',' << post.return_batches - pre.return_batches << '\n';
            if (id >= 2 && result.calls) throw std::runtime_error("pooled request allocated");
            if (id == 3 && post.remote_returns - pre.remote_returns != rounds * depth)
                throw std::runtime_error("unexpected remote return count");
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
