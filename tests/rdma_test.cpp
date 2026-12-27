#include "net/rdma.hpp"

#include <arpa/inet.h>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace axon::bulk::detail;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("RDMA staging check failed at line " + std::to_string(at.line()));
}

template<class Error>
void rejects(auto operation) {
    try { operation(); }
    catch (const Error&) { return; }
    throw std::runtime_error("unexpectedly accepted RDMA operation");
}

void staging() {
    using axon::memory::MemoryBudget;
    using axon::memory::Pool;
    using axon::status;
    auto budget = std::make_shared<MemoryBudget>(8192);
    const std::string ticket(32, '\0');
    const auto header = [&](std::uint32_t length) {
        RdmaHeader h{};
        std::memcpy(h.data(), "AXR1", 4);
        length = htonl(length);
        std::memcpy(h.data() + 4, &length, sizeof(length));
        std::memcpy(h.data() + 8, ticket.data(), ticket.size());
        return h;
    };
    for (const int error : {EMFILE, ENFILE, ENOBUFS, ENOMEM, EPROTO, ECONNABORTED, ECONNRESET})
        check(accept_error(error) == AcceptError::backoff);
    check(accept_error(EINTR) == AcceptError::retry &&
          accept_error(EAGAIN) == AcceptError::retry &&
          accept_error(EBADF) == AcceptError::fatal);
    // A positive ACK must cover an entire payload, or the following stream
    // header could start in the middle of the previous frame.
    const RdmaReader discard = [](auto, auto) {};
    check(!stage_rdma_frame(header(8), [](auto, auto, const auto&) { return true; }, discard));
    for (const auto bytes : {4u, 8u}) {
        rejects<std::runtime_error>([&] {
            stage_rdma_frame(header(8), [&](auto, auto, const RdmaReader& read) {
                std::vector<std::byte> buffer(bytes);
                read(buffer, Clock::now() + 1s);
                read(buffer, Clock::now() + 1s);
                return true;
            }, discard);
        });
    }
    {
        std::optional<Pool> pool{Pool({{128, 1, 1}}, budget)};
        auto rest = budget->reserve(budget->stats().limit_bytes - budget->stats().reserved_bytes);
        const std::byte* address{};
        {
            auto incoming = RdmaPayload::reserve(100, pool, budget).value();
            check(incoming.bytes().empty());
            check(RdmaPayload::reserve(1, pool, budget) == std::unexpected(status::busy));
            const auto deadline = Clock::now() + 5s;
            unsigned lookups = 0, reads = 0;
            const RdmaHandler handler = [&](auto key, auto size, const RdmaReader& read) {
                ++lookups;
                return key == ticket && incoming.receive(size, deadline, read);
            };
            const RdmaReader read = [&](auto out, auto until) {
                ++reads;
                check(out.size() == 100 && until == deadline);
                address = out.data();
                std::ranges::fill(out, std::byte{42});
            };
            auto bad = header(100);
            bad[0] = std::byte{};
            check(!stage_rdma_frame(bad, handler, read));
            check(!stage_rdma_frame(header(0), handler, read));
            check(!stage_rdma_frame(header(32 * 1024 * 1024 + 1), handler, read));
            check(!lookups);
            auto unknown = header(100);
            unknown.back() = std::byte{1};
            check(!stage_rdma_frame(unknown, handler, read));
            check(!stage_rdma_frame(header(101), handler, read));
            check(!incoming.receive(100, Clock::now(), read) && !reads);
            check(stage_rdma_frame(header(100), handler, read));
            check(!stage_rdma_frame(header(100), handler, read) && reads == 1);
            check(incoming.bytes().data() == address && incoming.bytes().size() == 100 &&
                  incoming.bytes().back() == std::byte{42});
            check(RdmaPayload::reserve(1, pool, budget) == std::unexpected(status::busy));
        }
        {
            auto next = RdmaPayload::reserve(128, pool, budget).value();
            struct Truncated {};
            rejects<Truncated>([&] {
                next.receive(128, Clock::now() + 5s, [&](auto out, auto) {
                    check(out.data() == address && out.front() == std::byte{});
                    out.front() = std::byte{1};
                    throw Truncated{};
                });
            });
            check(next.bytes().empty());
        }
        {
            auto late = RdmaPayload::reserve(128, pool, budget).value();
            check(!late.receive(128, Clock::now() + 5ms, [](auto out, auto until) {
                std::this_thread::sleep_until(until);
                out.back() = std::byte{1};
            }));
            check(late.bytes().empty());
        }
        check(!pool->stats().in_use_blocks && !budget->stats().failures);
    }
    check(!budget->stats().reserved_bytes);
    {
        auto fallback = RdmaPayload::reserve(8192, {}, budget).value();
        check(budget->stats().reserved_bytes == 8192);
        check(RdmaPayload::reserve(1, {}, budget) == std::unexpected(status::busy));
        check(fallback.receive(8192, Clock::now() + 1s,
            [](auto out, auto) { out.back() = std::byte{17}; }));
        check(fallback.bytes().size() == 8192 && fallback.bytes().back() == std::byte{17});
    }
    check(!budget->stats().reserved_bytes);
}

int main(int argc, char**) {
    staging();
    constexpr auto test_ip = "192.0.2.1";
    const std::string ticket(32, '\0');
    const std::vector<std::byte> frame(512 * 1024, std::byte{0x9e});
    const auto deadline = Clock::now() + 2s;
    auto decline = [](auto, auto, const RdmaReader&) { return false; };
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
    const std::optional<axon::memory::Pool> pool{axon::memory::Pool{{frame.size(), 1, 1}}};
    RdmaListener listener(ip, port, [&](auto key, auto size, const RdmaReader& read) {
        if (key != ticket || size != frame.size()) return false;
        auto payload = RdmaPayload::reserve(size, pool, {}).value();
        if (!payload.receive(size, Clock::now() + 5s, read) ||
            !std::ranges::equal(payload.bytes(), frame)) return false;
        const int n = ++received;
        if (n == 3) stalled = resume.wait_for(4s) != std::future_status::ready;
        return n != 2;
    });
    StagingSession session;
    send_rdma(ip, port, ticket, frame, Clock::now() + 5s, &session);
    rejects<std::runtime_error>([&] { send_rdma(ip, port, ticket, frame, Clock::now() + 5s, &session); });
    check(session.reuse_count() == 1);
    if (received != 2) throw std::runtime_error("unexpected RDMA receive count");

    // Withhold the third ACK until the sender's own deadline has fired. The
    // next transfer must still work, including in the same rsockets process.
    const auto until = Clock::now() + 2s;
    rejects<std::runtime_error>([&] { send_rdma(ip, port, ticket, frame, until, &session); });
    release.set_value();
    if (received != 3 || Clock::now() < until)
        throw std::runtime_error("sender did not wait for the ACK deadline");
    send_rdma(ip, port, ticket, frame, Clock::now() + 5s, &session);
    send_rdma(ip, port, ticket, frame, Clock::now() + 5s, &session);
    check(session.reuse_count() == 2);
    send_rdma(ip, port, ticket, frame, Clock::now() + 5s); // A second lane while the first is idle.
    if (stalled || received != 6) throw std::runtime_error("RDMA timeout recovery failed");
    std::cout << "PASS RDMA round-trip, rejected ticket, ACK timeout and recovery\n";
}
