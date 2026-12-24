#include "net/rdma.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace axon::bulk::detail;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

template<class Error>
void rejects(auto operation) {
    try { operation(); }
    catch (const Error&) { return; }
    throw std::runtime_error("unexpectedly accepted RDMA operation");
}

int main(int argc, char**) {
    constexpr auto test_ip = "192.0.2.1";
    const std::string ticket(32, '\0');
    const std::vector<std::byte> frame(512 * 1024, std::byte{0x9e});
    const auto deadline = Clock::now() + 2s;
    auto decline = [](auto, auto) { return false; };
    for (const auto* address : {"", "localhost", "127.0.0.1", "0.0.0.0", "224.0.1.2"})
        rejects<std::invalid_argument>([&] { RdmaListener listener(address, 9000, decline); });
    rejects<std::invalid_argument>([&] { RdmaListener listener(test_ip, 0, decline); });
    rejects<std::invalid_argument>([&] { RdmaListener listener(test_ip, 9000, {}); });
    rejects<std::invalid_argument>([&] { send_rdma(test_ip, 9000, "bad", frame, deadline); });
    rejects<std::invalid_argument>([&] { send_rdma(test_ip, 9000, ticket, {}, deadline); });
    rejects<std::runtime_error>([&] { send_rdma(test_ip, 9000, ticket, frame, Clock::now()); });

    const bool active = rdma_available();
    if (!active) {
        rejects<std::runtime_error>([&] { RdmaListener listener(test_ip, 9000, decline); });
        rejects<std::runtime_error>([&] { send_rdma(test_ip, 9000, ticket, frame, deadline); });
    }
    std::cout << "PASS RDMA validation, active port=" << active << '\n';
    if (argc == 1) return 0;

    const char* ip = std::getenv("AXON_RDMA_SMOKE_IPV4");
    const char* port_str = std::getenv("AXON_RDMA_SMOKE_PORT");
    if (!ip && !port_str) {
        std::cout << "SKIP RDMA device transfer (requires explicit address and port)\n";
        return 77;
    }
    if (!ip || !port_str || !active) throw std::runtime_error("RDMA smoke test unavailable");
    std::uint16_t port{};
    const auto* end = port_str + std::char_traits<char>::length(port_str);
    auto [ptr, error] = std::from_chars(port_str, end, port);
    if (error != std::errc{} || ptr != end || !port)
        throw std::invalid_argument("invalid RDMA smoke port");
    std::atomic<int> received{0};
    std::promise<void> release;
    auto resume = release.get_future();
    std::atomic<bool> stalled{false};
    RdmaListener listener(ip, port, [&](auto key, auto payload) {
        if (key != ticket || !std::ranges::equal(payload, frame)) return false;
        const int n = ++received;
        if (n == 3) stalled = resume.wait_for(4s) != std::future_status::ready;
        return n != 2;
    });
    send_rdma(ip, port, ticket, frame, Clock::now() + 5s);
    rejects<std::runtime_error>([&] { send_rdma(ip, port, ticket, frame, Clock::now() + 5s); });
    if (received != 2) throw std::runtime_error("unexpected RDMA receive count");

    // Withhold the third ACK until the sender's own deadline has fired. The
    // next transfer must still work, including in the same rsockets process.
    const auto until = Clock::now() + 2s;
    rejects<std::runtime_error>([&] { send_rdma(ip, port, ticket, frame, until); });
    release.set_value();
    if (received != 3 || Clock::now() < until)
        throw std::runtime_error("sender did not wait for the ACK deadline");
    send_rdma(ip, port, ticket, frame, Clock::now() + 5s);
    if (stalled || received != 4) throw std::runtime_error("RDMA timeout recovery failed");
    std::cout << "PASS RDMA round-trip, rejected ticket, ACK timeout and recovery\n";
}
