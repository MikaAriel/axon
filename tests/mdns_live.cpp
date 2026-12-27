#include <axon/bulk.hpp>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iostream>
#include <optional>
#include <semaphore>
#include <stdexcept>
#include <thread>

namespace {
using namespace axon::bulk;
using namespace std::chrono_literals;
using axon::clock;
using axon::net::route;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::string read(const char* path) {
    std::ifstream file(path);
    check(file.good(), "could not read test TLS material");
    return {std::istreambuf_iterator<char>(file), {}};
}

void offline(Peer& peer) {
    const auto until = clock::now() + 15s;
    while (peer.path_for(1) != route::reject && clock::now() < until)
        std::this_thread::sleep_for(20ms);
    check(!peer.wait_ready({clock::now() + 50ms}), "service still available after withdrawal");
    Frame frame(std::vector<std::byte>(1, std::byte{42}));
    const auto* data = frame.bytes().data();
    auto rejected = [&](const auto& result) {
        check(!result && result.error().reason == axon::status::unavailable &&
              result.error().sent == axon::delivery::not_sent, "offline submission accepted");
        check(frame.bytes().data() == data, "offline rejection lost the input");
    };
    rejected(peer.ask({clock::now() + 5s}, std::move(frame)));
    rejected(peer.send({clock::now() + 5s}, std::move(frame)));
}

void roundtrip(Peer& peer, std::size_t size, std::uint64_t expected) {
    auto payload = peer.prepare(size, [](auto bytes) { std::ranges::fill(bytes, std::byte{42}); });
    check(peer.send({clock::now() + 5s}, Frame(payload)).has_value(), "send rejected");
    auto accepted = peer.ask({clock::now() + 5s}, std::move(payload));
    check(accepted.has_value(), "ask rejected");
    auto result = accepted->get();
    check(result && result->reply == expected && result->path == route::inline_rpc &&
          result->bytes == size && peer.failed_sends() == 0, "unexpected mTLS delivery");
}

Handler responder(std::atomic<unsigned>& calls, std::uint64_t id) {
    return [&calls, id](axon::context, Bytes bytes) {
        ++calls;
        check(std::ranges::all_of(bytes, [](auto b) { return b == std::byte{42}; }), "bad frame");
        return id;
    };
}
}  // namespace

int main(int argc, char** argv) try {
    check(argc == 8, "expected two identities, two ports and a service name");
    auto cert = read(argv[1]);
    Credentials tls{cert, cert, read(argv[2])};
    Config browser;
    browser.transport = Transport::grpc;
    browser.discovery = axon::discovery::Service{.name = argv[5], .interface = "lo",
                                                .service = "_lab-1._tcp.local."};
    Peer peer(browser, {}, tls);
    offline(peer);

    std::atomic<unsigned> first_calls{}, second_calls{}, pinned_calls{};
    auto first = browser;
    first.target = "127.0.0.1:" + std::string(argv[3]);
    first.inline_bytes = first.max_bytes = 4;
    {
        Server original(first, responder(first_calls, 1), tls);
        check(peer.wait_ready({axon::clock::now() + 15s}), "initial service was not discovered");
        check(peer.path_for(8) == route::reject, "first receiver limit ignored");
        roundtrip(peer, 4, 1);
    }
    offline(peer);

    auto second = browser;
    second.target = "127.0.0.1:" + std::string(argv[4]);
    check(first.target != second.target, "expected distinct ports");
    Server moved(second, responder(second_calls, 2), tls);
    check(peer.wait_ready({axon::clock::now() + 15s}), "same peer did not reconnect");
    roundtrip(peer, 8, 2);  // Also verifies the old 4-byte limit was renegotiated.

    auto fixed = first;
    fixed.discovery.reset();
    {
        Server unadvertised(fixed, responder(pinned_calls, 3), tls);
        Peer pinned(first, {}, tls);  // Explicit target wins while port two is advertised.
        roundtrip(pinned, 4, 3);
    }
    check(first_calls == 2 && second_calls == 2 && pinned_calls == 2, "misrouted or replayed work");
    peer.close();

    // Keep DNS unchanged across TLS identity and server-generation changes.
    browser.discovery->name += "-fixed";
    const auto other = read(argv[6]);
    tls.ca += other;
    Credentials wrong{tls.ca, other, read(argv[7])};
    std::atomic<unsigned> restart_calls{};
    std::optional<axon::discovery::Announcer> stable(std::in_place, *browser.discovery, fixed.target);
    Peer retry(browser, {}, tls);
    {
        Server wrong_identity(fixed, responder(restart_calls, 4), wrong);
        Peer by_ip(fixed, {}, tls);
        roundtrip(by_ip, 4, 4);  // Same CA set, but only the IP identity matches.
        check(!retry.wait_ready({axon::clock::now() + 2s}), "accepted an IP-only certificate via DNS");
    }
    {
        Server good(fixed, responder(restart_calls, 5), tls);
        check(retry.wait_ready({axon::clock::now() + 12s}), "failed to recover from TLS mismatch");
        roundtrip(retry, 4, 5);
    }
    offline(retry); // No DNS goodbye. The periodic Hello must retire the old session.
    {
        std::binary_semaphore entered{0}, resume{0};
        std::atomic<unsigned> calls_on_withdrawal{};
        Server restarted(fixed, [&, reply = responder(restart_calls, 6)](axon::context ctx, Bytes bytes) {
            if (bytes.size() == 4) return reply(ctx, bytes);
            if (++calls_on_withdrawal == 1) {
                entered.release();
                check(resume.try_acquire_for(4s), "withdrawal did not complete in time");
            }
            return std::uint64_t{7};
        }, tls);
        check(retry.wait_ready({axon::clock::now() + 12s}), "same-address restart not detected");
        roundtrip(retry, 4, 6);

        // Hold the sole dispatch worker in a real call. Withdraw DNS while
        // the server remains healthy, so a stale dispatch would succeed.
        auto submit = [&] {
            return retry.ask({axon::clock::now() + 5s}, Frame(std::vector<std::byte>(1)));
        };
        auto active = submit();
        check(active && entered.try_acquire_for(2s), "first request did not reach the server");
        auto queued = submit();
        check(queued.has_value(), "second request was not queued");
        stable.reset();
        offline(retry);
        resume.release();
        auto completed = active->get();
        check(completed && completed->reply == 7, "lost the in-flight reply on withdrawal");
        auto revoked = queued->get();
        check(!revoked && revoked.error().reason == axon::status::unavailable &&
              revoked.error().sent == axon::delivery::not_sent && calls_on_withdrawal == 1,
              "queued request reached the revoked service or had the wrong delivery status");
    }
    check(restart_calls == 6, "unexpected number of handler invocations");
    std::cout << "PASS loopback mDNS registration, withdrawal, port change, mTLS, static precedence\n";
} catch (const std::exception& error) {
    std::cerr << "mDNS live test failed: " << error.what() << '\n';
    return 1;
}
