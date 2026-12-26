// Run under taskset with the sender and worker CPUs allowed, e.g. -c 18,19.
// Both Peers use only in-process dispatch. Time prepare through receipt.
#include <axon/net/peer.hpp>
#include <axon/task/thread.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
using namespace axon::bulk;
using Clock = axon::clock;
constexpr unsigned requests = 32;

struct Receiver {
    std::uint64_t received = 0;
    std::uint64_t operator()(axon::context, Bytes bytes) {
        if (bytes.size() != 1024 && bytes.size() != 65536)
            throw std::runtime_error("unexpected frame size");
        std::uint64_t sequence;
        std::memcpy(&sequence, bytes.data(), sizeof(sequence));
        if (sequence != ++received) throw std::runtime_error("out-of-order frame");
        std::uint64_t sum = 0;
        for (std::size_t j = sizeof(sequence); j < bytes.size(); j += 64)
            sum += std::to_integer<unsigned>(bytes[j]);
        return (sequence << 32) | sum;
    }
};

void sample(Peer& peer, bool pooled, std::size_t n, unsigned launch, unsigned repeat,
            unsigned position, int sender_cpu, int peer_cpu) {
    // Paired cases send the same sequence numbers, including the warmup.
    std::uint64_t sequence = (repeat * 2 + position / 2) * requests;
    const Producer fill = [&](std::span<std::byte> bytes) {
        std::fill_n(bytes.data(), bytes.size() / 2, std::byte(1 + sequence % 255));
        std::memcpy(bytes.data(), &sequence, sizeof(sequence));
    };
    std::uint64_t checksum = 0;
    const auto start = Clock::now();
    for (unsigned i = 0; i < requests; ++i) {
        ++sequence;
        auto frame = peer.prepare(n, fill);
        auto pending = peer.ask({Clock::now() + std::chrono::seconds(5)}, std::move(frame));
        if (!pending || !frame.bytes().empty()) throw std::runtime_error("submit failed");
        const auto ack = pending->get();
        const auto expected = (sequence << 32) | ((1 + sequence % 255) * (n / 128));
        if (!ack || ack->path != axon::net::route::view || ack->bytes != n ||
            ack->reply != expected)
            throw std::runtime_error("invalid thread receipt");
        checksum += ack->reply;
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
    const auto stats = peer.frame_pool_stats();
    if (stats.has_value() != pooled ||
        (stats && (stats->hits != sequence || stats->misses || stats->growths ||
                   stats->in_use_blocks || stats->in_use_bytes ||
                   stats->reserved_bytes != 1024 + 65536)))
        throw std::runtime_error("unexpected frame pool usage");
    if (repeat)
        std::cout << launch << ',' << repeat << ',' << position + 1 << ','
                  << (pooled ? "pool" : "stock") << ',' << n << ',' << requests << ','
                  << ns.count() << ',' << checksum << ',' << sender_cpu << ',' << peer_cpu << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
    const std::string_view arg = argc == 2 ? argv[1] : "";
    if (arg != "1" && arg != "2" && arg != "3") {
        std::cerr << "usage: pool_peer_bench 1 | 2 | 3\n";
        return 2;
    }
    const unsigned launch = arg.front() - '0';
    const auto cpus = axon::task::allowed_cpus();
    if (cpus.size() < 2) throw std::runtime_error("need two allowed CPUs");
    Config config;
    config.transport = Transport::thread;
    config.target = "bench";
    config.peer_cpu = cpus[1];
    Peer stock(config, Receiver{});
    config.frame_pool = {{1024, 1, 1}, {65536, 1, 1}};
    Peer pool(config, Receiver{});
    // Both workers must inherit the original CPU mask before we narrow it.
    axon::task::pin_current_thread(cpus[0]);
    std::cout << "launch,repeat,position,case,bytes,requests,elapsed_ns,checksum,sender_cpu,peer_cpu\n";
    for (unsigned r = 0; r <= 30; ++r) {
        const unsigned reverse = (r + launch) % 2;
        const unsigned swap = (((r + 1) / 2 + launch) % 2) ^ (r % 2);
        for (unsigned pos = 0; pos < 4; ++pos) {
            const unsigned index = pos ^ (2 * swap) ^ reverse;
            const bool pooled = index % 2;
            sample(pooled ? pool : stock, pooled, index < 2 ? 1024 : 65536,
                   launch, r, pos, cpus[0], cpus[1]);
        }
    }
} catch (const std::exception& error) {
    std::cerr << "pool_peer_bench: " << error.what() << '\n';
    return 1;
}
