// A single verified AXON client and an IP-bound mTLS receiver. tests/run.sh
// supplies a private directory and a loopback certificate for the smoke test.
#include <axon/bulk.hpp>

#include <arpa/inet.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <semaphore>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace axon::bulk;
using namespace std::chrono_literals;
using Clock = axon::clock;
namespace fs = std::filesystem;
constexpr std::size_t MiB = 1024 * 1024;
constexpr std::size_t limit = 4 * MiB;

void require(bool value, const char* error) {
    if (!value) throw std::runtime_error(error);
}

std::string pem(const fs::path& path) {
    std::ifstream file(path);
    require(file.good(), "cannot read test TLS identity");
    return {std::istreambuf_iterator<char>(file), {}};
}

// The first four bytes carry a changing sequence number. The receiver verifies
// the rest of the frame and returns the number for the sender to check.
Bytes pattern() {
    static const auto data = [] {
        std::vector<std::byte> bytes(limit);
        for (std::size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = std::byte((i * 17 + i / 127) & 255);
        return bytes;
    }();
    return data;
}

std::uint64_t verify(axon::context, Bytes input) {
    std::uint32_t id{};
    require(input.size() >= sizeof(id) && input.size() <= limit, "unexpected frame size");
    std::memcpy(&id, input.data(), sizeof(id));
    auto body = input.subspan(sizeof(id));
    require(std::memcmp(body.data(), pattern().data(), body.size()) == 0, "corrupt frame");
    return ntohl(id);
}

void serve(const Config& cfg, const Credentials& tls, const fs::path& dir) {
    require(!fs::exists(dir / "ready") && !fs::exists(dir / "stop"), "use a fresh test directory");
    Server server(cfg, verify, tls);
    std::ofstream ready(dir / "ready");
    ready << "ready\n";
    ready.close();
    require(ready.good(), "cannot signal server readiness");
    const auto end = Clock::now() + 120s;
    while (fs::exists(dir) && !fs::exists(dir / "stop")) {
        require(Clock::now() < end, "test server timeout");
        std::this_thread::sleep_for(20ms);
    }
}

void parallel_test(Config cfg, const Credentials& tls) {
    std::binary_semaphore started{0}, resume{0};
    std::atomic<bool> first_done{false};
    std::atomic<int> calls{0};
    Server server(cfg, [&](axon::context, Bytes input) {
        ++calls;
        auto id = std::to_integer<unsigned>(input.front());
        if (id == 1) {
            started.release();
            require(resume.try_acquire_for(4s), "missing release");
            first_done = true;
        }
        if (id == 2) require(first_done, "out of order on the same key");
        return id;
    }, tls);
    cfg.rpc_channels = 2;
    cfg.queue_slots = 4;
    cfg.request_slots = 5;
    cfg.max_inflight_bytes = 192;
    cfg.frame_pool = {{64, 4, 4}};
    Peer peer(cfg, {}, tls);
    bool filled = false;
    auto oversized = peer.try_prepare(193, [&](auto) { filled = true; });
    require(!oversized && oversized.error() == axon::status::invalid && !filled &&
            peer.path_for(193) == axon::net::route::reject, "permanently oversized request prepared");
    auto make = [&](unsigned id) {
        return peer.prepare(64, [=](auto bytes) { bytes.front() = std::byte(id); });
    };
    const axon::context ctx{Clock::now() + 5s};
    auto first = peer.ask_ordered(ctx, 0, make(1)).value();
    require(started.try_acquire_for(2s), "first dispatch stalled");
    auto second = peer.ask_ordered(ctx, 0, make(2)).value();
    std::stop_source stop;
    auto cancelled = peer.ask_ordered({ctx.deadline, stop.get_token()}, 0, make(3)).value();
    auto third = make(4);
    auto busy = peer.ask_ordered(ctx, 1, std::move(third));
    require(!busy && busy.error().reason == axon::status::busy && third.bytes().size() == 64,
            "cross-channel byte limit or ownership lost");
    stop.request_stop();
    resume.release();
    require(first.get().value().reply == 1 && second.get().value().reply == 2, "FIFO failed");
    const auto skipped = cancelled.get();
    require(!skipped && skipped.error().reason == axon::status::cancelled &&
            skipped.error().sent == axon::delivery::not_sent, "cancellation failed");
    first_done = false;
    auto blocked = peer.ask_ordered(ctx, 0, make(1)).value();
    require(started.try_acquire_for(2s), "second dispatch stalled");
    auto other = peer.ask_ordered(ctx, 1, std::move(third)).value();
    require(other.wait_for(2s) == std::future_status::ready && other.get().value().reply == 4 &&
            !first_done, "independent requests serialized");
    auto last = peer.ask_ordered(ctx, 0, make(2)).value();
    peer.close();
    resume.release();
    require(blocked.get().value().reply == 1 && last.get().value().reply == 2 &&
            calls == 5 && !peer.frame_pool_stats()->in_use_blocks, "drain/release failed");
    cfg.queue_slots = 2;
    Peer split(cfg, {}, tls);
    auto prepare = [&](unsigned id) { return split.prepare(64, [=](auto b) { b.front() = std::byte(id); }); };
    first_done = false;
    auto head = split.ask_ordered(ctx, 0, prepare(1)).value();
    require(started.try_acquire_for(2s), "no blocked head");
    auto tail = split.ask_ordered(ctx, 0, prepare(2)).value();
    auto independent = prepare(4);
    auto full = split.ask_ordered(ctx, 0, std::move(independent));
    require(!full && full.error().reason == axon::status::busy, "keyed request changed lanes");
    auto bypass = split.ask(ctx, std::move(independent)).value();
    require(bypass.wait_for(2s) == std::future_status::ready && bypass.get().value().reply == 4 &&
            !first_done, "one full lane blocked independent traffic");
    resume.release();
    require(head.get().value().reply == 1 && tail.get().value().reply == 2, "split FIFO failed");
}

void measure(Config cfg, const Credentials& tls, bool smoke, std::size_t channels,
             std::size_t window, bool direct) {
    cfg.rpc_channels = channels;
    cfg.queue_slots = std::max(channels, window * 2);
    cfg.request_slots = window * 2 + 1;
    cfg.frame_pool = {{limit, window, window}};
    Peer peer(cfg, {}, tls);
    const auto end = Clock::now() + 90s;
    std::uint32_t seq = 0;
    struct Request {
        Clock::time_point start;
        std::uint32_t id;
        Pending pending;
    };
    Clock::duration prepare{}, submit{}, wait{};
    const auto send = [&](std::size_t size, bool corrupt = false) {
        const auto now = Clock::now();
        require(now < end, "client timeout");
        const auto id = htonl(++seq);
        auto frame = direct && !corrupt
            ? peer.copy_body(std::as_bytes(std::span(&id, 1)), pattern().first(size - sizeof(id))).value()
            : peer.prepare(size, [&](auto dest) {
            std::memcpy(dest.data(), &id, sizeof(id));
            std::memcpy(dest.data() + sizeof(id), pattern().data(), size - sizeof(id));
            if (corrupt) dest.back() ^= std::byte{1};
        });
        const auto prepared = Clock::now();
        auto task = peer.ask({std::min(end, now + 5s)}, std::move(frame));
        submit += Clock::now() - prepared;
        prepare += prepared - now;
        require(task.has_value(), "request rejected");
        return Request{now, seq, std::move(*task)};
    };
    const auto receive = [&](Request request, std::size_t size, bool corrupt = false) {
        const auto before = Clock::now();
        auto result = request.pending.get();
        wait += Clock::now() - before;
        if (corrupt) {
            require(!result && result.error().reason == axon::status::internal &&
                    result.error().sent == axon::delivery::uncertain,
                    "corrupted frame was not rejected");
        } else {
            require(result && result->path == axon::net::route::inline_rpc &&
                    result->bytes == size && result->reply == request.id, "wrong or missing TLS receipt");
        }
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - request.start).count();
    };
    if (smoke) {
        receive(send(64, true), 64, true);
        direct = true;
    }
    struct Case { std::size_t bytes; int calls; };
    for (const auto [size, calls] : {Case{64, 500}, Case{65536, 200}, Case{MiB, 100}, Case{limit, 100}}) {
        const int warmup = smoke ? 1 : std::max(5, int(window));
        const int n = smoke ? 3 : calls;
        for (int i = 0; i < warmup; ++i) receive(send(size), size);
        std::vector<std::int64_t> ns(n);
        std::vector<Request> requests(window);
        prepare = submit = wait = Clock::duration::zero();
        const auto begin = Clock::now();
        // Caller-observed latency includes waiting for earlier receipts.
        for (int i = 0; i < n + int(window); ++i) {
            auto& slot = requests[i % window];
            if (i >= int(window)) ns[i - window] = receive(std::move(slot), size);
            if (i < n) slot = send(size);
        }
        const auto total = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
        std::ranges::sort(ns);
        const auto ns_count = [](auto t) { return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count(); };
        std::cout << R"({"path":"grpc_mtls","bytes":)" << size << R"(,"warmup":)" << warmup
                  << R"(,"channels":)" << channels << R"(,"window":)" << window
                  << R"(,"direct":)" << (direct ? "true" : "false")
                  << R"(,"prepare_total_ns":)" << ns_count(prepare) << R"(,"submit_total_ns":)" << ns_count(submit)
                  << R"(,"receipt_wait_total_ns":)" << ns_count(wait)
                  << R"(,"verified":)" << n << R"(,"p50_ns":)" << ns[(n - 1) / 2]
                  << R"(,"p95_ns":)" << ns[(95 * n + 99) / 100 - 1]
                  << R"(,"p99_ns":)" << ns[(99 * n + 99) / 100 - 1] << R"(,"max_ns":)" << ns.back()
                  << R"(,"elapsed_ns":)" << total << R"(,"payload_gbps":)" << (8.0 * size * n / total)
                  << "}" << std::endl;
    }
}
} // namespace

int main(int argc, char** argv) try {
    require(argc >= 5 && argc <= 8,
            "usage: axon_bulk_network_bench serve|test|bench|copy|parallel YAML TLS_DIR PORT "
            "[SERVER_IPV4 [CHANNELS [WINDOW]]]");
    const std::string role = argv[1];
    require(role == "serve" || role == "test" || role == "bench" || role == "copy" ||
            role == "parallel", "invalid role");
    auto cfg = load_config(argv[2], "remote");
    require(cfg.transport == Transport::grpc && !cfg.discovery && !cfg.rdma_port,
            "expected a fixed gRPC network endpoint");
    const char* host = argc >= 6 ? argv[5] : "127.0.0.1";
    const auto depth = [](std::string_view value) {
        require(value.size() == 1 && value[0] >= '1' && value[0] <= '8', "expected 1..8 channels or requests");
        return value[0] - '0';
    };
    const auto channels = argc >= 7 ? depth(argv[6]) : 1;
    const auto window = argc >= 8 ? depth(argv[7]) : channels;
    in_addr address{};
    require(inet_pton(AF_INET, host, &address) == 1 && (ntohl(address.s_addr) >> 24) > 0 &&
            (ntohl(address.s_addr) >> 24) < 224, "expected a unicast IPv4 address");
    const std::string_view port = argv[4];
    unsigned number{};
    const auto [last, ec] = std::from_chars(port.data(), port.data() + port.size(), number);
    require(ec == std::errc{} && last == port.data() + port.size() && number && number <= 65535,
            "expected TCP port 1..65535");
    cfg.target = std::string(host) + ":" + std::to_string(number);
    cfg.mode = axon::net::bulk_mode::inline_only;
    cfg.max_bytes = cfg.inline_bytes = limit;
    cfg.timeout_ms = 5000;
    const fs::path dir = argv[3];
    // The two-host certificate helper issues distinct identities under a test CA.
    const bool pair = fs::exists(dir / "ca.pem");
    const auto cert = pem(dir / (pair ? "cert.pem" : "cert"));
    Credentials tls{pair ? pem(dir / "ca.pem") : cert, cert, pem(dir / (pair ? "key.pem" : "key"))};
    (void)pattern();
    if (role == "serve") serve(cfg, tls, dir);
    else if (role == "parallel") parallel_test(cfg, tls);
    else measure(cfg, tls, role == "test", channels, window, role == "copy");
} catch (const std::exception& error) {
    std::cerr << "AXON network test failed: " << error.what() << '\n';
    return 1;
}
