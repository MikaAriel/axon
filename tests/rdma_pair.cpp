// Exercise the public AXON API across two processes, potentially on different hosts.
#include <axon/net.hpp>

#include <array>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {
using namespace axon::bulk;
using namespace std::chrono_literals;
using axon::net::route;

// Include one inline-eligible frame and repeat a size with different contents.
constexpr std::array<std::size_t, 5> sizes{4096, 65536, 524288, 1048576, 524288};

std::byte sample(std::size_t frame, std::size_t offset) {
    return std::byte((offset * 13 + offset / 511 + frame * 37) % 256);
}

std::uint64_t reply(std::size_t frame) {
    return 0x41584f4e00000000ULL + frame;
}

void receive(const Config& config, const Credentials& tls) {
    std::mutex mutex;
    std::condition_variable changed;
    std::size_t received = 0;
    bool invalid = false;
    {
        Server server(config, [&](axon::context, Bytes bytes) -> std::uint64_t {
            std::lock_guard lock(mutex);
            const auto index = received++;
            bool valid = index < sizes.size() && bytes.size() == sizes[index];
            for (std::size_t i = 0; valid && i < bytes.size(); ++i)
                valid = bytes[i] == sample(index, i);
            if (!valid) invalid = true;
            std::cout << "AXON receive frame=" << index << " bytes=" << bytes.size()
                      << " verified=" << valid << std::endl;
            changed.notify_one();
            return valid ? reply(index) : 0;
        }, tls);
        std::cout << "AXON LISTENING " << config.target << " rdma_port=" << config.rdma_port << std::endl;
        std::unique_lock lock(mutex);
        if (!changed.wait_for(lock, 90s, [&] { return invalid || received >= sizes.size(); }))
            throw std::runtime_error("timed out after " + std::to_string(received) + " frames");
    }
    if (invalid || received != sizes.size())
        throw std::runtime_error("wrong payload, order or delivery count");
}

void transmit(const Config& config, const Credentials& tls) {
    Peer peer(config, {}, tls);
    for (std::size_t index = 0; index < sizes.size(); ++index) {
        const auto size = sizes[index];
        if (peer.path_for(size) != route::rdma)
            throw std::runtime_error("RDMA not negotiated");
        auto frame = peer.prepare(size, [index](std::span<std::byte> dest) {
            for (std::size_t i = 0; i < dest.size(); ++i) dest[i] = sample(index, i);
        });
        axon::context ctx{axon::clock::now() + std::chrono::milliseconds(config.timeout_ms)};
        auto request = peer.ask(ctx, std::move(frame));
        if (!request) throw std::runtime_error("submission rejected");
        if (request->wait_until(ctx.deadline) != std::future_status::ready)
            throw std::runtime_error("reply timed out");
        auto result = request->get();
        if (!result)
            throw std::runtime_error("transfer failed at frame " + std::to_string(index) +
                                     " status=" + std::to_string(int(result.error().reason)) +
                                     " delivery=" + std::to_string(int(result.error().sent)));
        if (result->path != route::rdma || result->bytes != size || result->reply != reply(index))
            throw std::runtime_error("wrong route, size or acknowledgment");
        std::cout << "AXON send frame=" << index << " route=rdma bytes=" << size
                  << " ack=ok" << std::endl;
    }
}

std::uint16_t port(std::string_view text) {
    std::uint16_t value{};
    const auto [end, error] = std::from_chars(text.begin(), text.end(), value);
    if (error != std::errc{} || end != text.end() || !value)
        throw std::invalid_argument("invalid port");
    return value;
}

std::string pem(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("cannot read " + path);
    return {std::istreambuf_iterator<char>(input), {}};
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 6 || (std::string_view(argv[1]) != "server" && std::string_view(argv[1]) != "client"))
        throw std::invalid_argument("axon_rdma_pair server|client SERVER_IPV4 GRPC_PORT RDMA_PORT TLS_DIR");
    const std::string_view role(argv[1]);
    Config config;
    config.transport = Transport::grpc;
    config.mode = axon::net::bulk_mode::require_rdma;
    config.rdma_ipv4 = argv[2];
    config.target = config.rdma_ipv4 + ":" + std::to_string(port(argv[3]));
    config.rdma_port = port(argv[4]);
    config.timeout_ms = 20000;
    config.inline_bytes = 4096;
    config.max_bytes = 1048576;
    if (role == "server") config.rdma_pool = {{config.max_bytes, 1, 1}};
    validate(config);
    const std::string dir(argv[5]);
    Credentials tls{pem(dir + "/ca.pem"), pem(dir + "/cert.pem"), pem(dir + "/key.pem")};
    if (role == "server") receive(config, tls);
    else transmit(config, tls);
    std::cout << "AXON PASS " << role << " mode=require_rdma frames=" << sizes.size()
              << " bytes=" << std::accumulate(sizes.begin(), sizes.end(), std::size_t{}) << std::endl;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "AXON FAIL " << e.what() << std::endl;
    return 1;
}
