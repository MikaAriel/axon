#include <axon/bulk.hpp>
#include <axon/memory/budget.hpp>
#include <axon/task.hpp>
#include <algorithm>
#include <atomic>
#include <ctime>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <latch>
#include <source_location>
#include <thread>
#include <unistd.h>

namespace {
using namespace axon::bulk;
using axon::net::bulk_mode;
using axon::net::route;
using axon::status;
using Clock = axon::clock;
using namespace std::chrono_literals;
constexpr std::size_t MiB = 1024 * 1024;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("integration check failed at line " + std::to_string(at.line()));
}

std::string read(const std::string& file) {
    std::ifstream in(file);
    return {std::istreambuf_iterator<char>(in), {}};
}

void fill(std::span<std::byte> bytes) {
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<std::byte>((17 * i + i / 4096) & 255);
}
Bytes reference() {
    static const auto data = [] {
        std::vector<std::byte> value(32 * MiB);
        fill(value);
        return value;
    }();
    return data;
}
std::uint64_t verify(axon::context, Bytes bytes) {
    check(bytes.size() <= reference().size());
    check(std::memcmp(bytes.data(), reference().data(), bytes.size()) == 0);
    return bytes.size() + 100;
}
axon::context ctx() { return {Clock::now() + 5s}; }

void roundtrip(Peer& peer, Frame frame, route expected) {
    auto size = frame.bytes().size();
    auto task = peer.ask(ctx(), std::move(frame));
    check(task && frame.bytes().empty());
    auto ack = task->get();
    if (!ack) {
        std::cerr << "roundtrip size=" << size << " route=" << static_cast<int>(expected)
                  << " reason=" << static_cast<int>(ack.error().reason)
                  << " delivery=" << static_cast<int>(ack.error().sent) << '\n';
    }
    check(ack && ack->path == expected && ack->bytes == size && ack->reply == size + 100);
}

// Force one active job and a full byte budget without relying on scheduler timing.
void pressure(const Config& cfg) {
    std::latch started{1}, release{1};
    std::atomic<int> calls{};
    Peer peer(cfg, [&](axon::context, Bytes input) {
        if (++calls == 1) {
            started.count_down();
            release.wait();
        }
        return input.size();
    });
    auto original = peer.prepare(32 * MiB, fill);
    auto handle = original;
    check(peer.send(ctx(), std::move(handle)).has_value());
    started.wait();
    std::stop_source cancel;
    auto cancelled = peer.ask({ctx().deadline, cancel.get_token()}, Frame(original));
    auto queued = peer.ask(ctx(), Frame(original));
    auto busy = peer.send(ctx(), std::move(original));
    cancel.request_stop();
    release.count_down();
    check(!busy && busy.error().reason == status::busy && original.bytes().size() == 32 * MiB);
    check(cancelled && queued);
    auto result = cancelled->get();
    check(!result && result.error().reason == status::cancelled);
    check(queued->get().has_value() && calls == 2);
    peer.close();
    auto closed = peer.ask(ctx(), std::move(original));
    check(!closed && closed.error().reason == status::closed && !original.bytes().empty());
}

void exercise(const Config& worker, Config local, Config remote, const Credentials& tls) {
    pressure(worker);
    remote.peer_cpu = axon::task::allowed_cpus().back();
    auto misplaced = local;
    misplaced.target += ".misplaced";
    misplaced.peer_cpu = remote.peer_cpu;
    bool invalid_server = false;
    try { Server wrong(misplaced, verify); } catch (const std::invalid_argument&) { invalid_server = true; }
    check(invalid_server);
    misplaced.peer_cpu.reset();
    for (auto extra : {false, true}) {
        auto peer_only = misplaced;
        if (extra) peer_only.request_slots = 3;
        else peer_only.queue_slots = 2;
        invalid_server = false;
        try { Server wrong(peer_only, verify); } catch (const std::invalid_argument&) { invalid_server = true; }
        check(invalid_server);
    }
    misplaced.frame_pool = {{64, 1, 1}};
    invalid_server = false;
    try { Server wrong(misplaced, verify); } catch (const std::invalid_argument&) { invalid_server = true; }
    check(invalid_server);
    Peer b(worker, verify), c(local), d(remote, {}, tls);
    auto boundary = local.crossover_bytes.value();
    check(c.path_for(boundary - 1) == route::inline_uds && c.path_for(boundary) == route::shared);
    check(c.path_for(0) == route::reject && c.path_for(32 * MiB + 1) == route::reject);
    {
        auto cfg = local;
        cfg.frame_pool = {{64, 1, 1}};
        cfg.trace_transfers = true;
        cfg.shm_budget = std::make_shared<axon::memory::MemoryBudget>(boundary);
        Peer pooled(cfg);
        auto small = pooled.prepare(32, fill);
        check(pooled.frame_pool_stats().value().in_use_blocks == 1);
        // A full pool must not block or replace the sealed SHM path.
        auto sealed = pooled.try_prepare(boundary, fill).value();
        check(::close(sealed.duplicate_fd()) == 0);
        auto blocked = pooled.try_prepare(boundary, fill);
        check(!blocked && blocked.error() == status::busy);
        auto data = reference().first(boundary);
        check(pooled.copy_body({}) == std::unexpected(status::invalid));
        check(pooled.copy_body(data.first(32)) == std::unexpected(status::busy));
        check(pooled.copy_body(data) == std::unexpected(status::busy));
        auto staging = pooled.ask(ctx(), Frame({data.begin(), data.end()})).value().get();
        check(!staging && staging.error().reason == status::busy &&
              staging.error().sent == axon::delivery::not_sent);
        roundtrip(pooled, std::move(sealed), route::shared);
        roundtrip(pooled, std::move(small), route::inline_uds);
        roundtrip(pooled, Frame({data.begin(), data.end()}), route::shared);
        check(!cfg.shm_budget->stats().reserved_bytes);
        auto stats = pooled.diagnostics();
        check(stats.prepared_shm == 1 && stats.shm_direct == 1 && stats.shm_copied == 1 &&
              stats.inline_uds == 1 && stats.copy_bytes == boundary + 32 &&
              stats.dispatched == 4 && stats.failed == 1 &&
              stats.shm_prepare_ns >= stats.shm_mapping_ns + stats.shm_seal_ns);
        auto direct = pooled.copy_body(data.first(4), data.subspan(4)).value();
        check(::close(direct.duplicate_fd()) == 0);
        roundtrip(pooled, std::move(direct), route::shared);
        roundtrip(pooled, pooled.copy_body(data.first(32)).value(), route::inline_uds);
    }
    {
        auto cfg = local;
        cfg.target += ".budget";
        cfg.shm_budget = std::make_shared<axon::memory::MemoryBudget>(boundary - 1);
        Server receiver(cfg, verify);
        cfg.shm_budget.reset();
        Peer sender(cfg);
        auto denied = sender.ask(ctx(), sender.prepare(boundary, fill)).value().get();
        check(!denied && denied.error().reason == status::busy &&
              denied.error().sent == axon::delivery::not_sent);
    }
    for (auto* peer : {&b, &c, &d}) {
        roundtrip(*peer, peer->copy_body(reference().first(32)).value(), peer == &b ? route::view :
                  peer == &d ? route::inline_rpc : route::inline_uds);
        for (auto n : {std::size_t(32), boundary - 1, boundary, 8 * MiB, 32 * MiB}) {
            auto path = peer == &b ? route::view : peer == &d ? route::inline_rpc :
                        n < boundary ? route::inline_uds : route::shared;
            auto frame = peer->prepare(n, fill);
            auto expired = peer->ask({Clock::now()}, std::move(frame));
            check(!expired && expired.error().reason == status::expired && frame.bytes().size() == n);
            check(peer->send(ctx(), Frame(frame)).has_value());
            roundtrip(*peer, std::move(frame), path);
            check(peer->failed_sends() == 0);
        }
    }
    auto data = reference().first(8 * MiB);
    roundtrip(c, Frame({data.begin(), data.end()}), route::shared);
    // Simulate loss of the descriptor socket after negotiation. The frame is
    // small enough for ordinary RPC but must not be resubmitted on that path.
    auto socket = local.target + ".shm";
    std::filesystem::rename(socket, socket + ".offline");
    auto lost = c.ask(ctx(), c.prepare(boundary, fill)).value().get();
    std::filesystem::rename(socket + ".offline", socket);
    check(!lost && lost.error().sent == axon::delivery::uncertain);
    roundtrip(c, c.prepare(boundary, fill), route::shared);

    // Losing an ACK cannot justify running a side-effecting handler twice.
    std::atomic<int> attempts{};
    auto failing = local;
    failing.target += ".failure";
    Server receiver(failing, [&](axon::context, Bytes) -> std::uint64_t {
        ++attempts;
        throw std::runtime_error("failed after dispatch");
    });
    Peer sender(failing);
    auto uncertain = sender.ask(ctx(), sender.prepare(boundary, fill)).value().get();
    check(!uncertain && uncertain.error().sent == axon::delivery::uncertain && attempts == 1);
    local.mode = bulk_mode::require_shm;
    Peer forced(local);
    roundtrip(forced, forced.prepare(8, fill), route::shared);
    local.mode = bulk_mode::inline_only;
    local.inline_bytes = local.max_bytes;
    Peer direct(local);
    roundtrip(direct, direct.prepare(8 * MiB, fill), route::inline_uds);
    local.target += ".plain";
    local.mode = bulk_mode::automatic;
    Peer fallback(local);
    roundtrip(fallback, fallback.prepare(8 * MiB, fill), route::inline_uds);
    local.mode = bulk_mode::require_shm;
    bool rejected = false;
    try { Peer wrong(local); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected);
    rejected = false;
    try { Peer no_tls(remote); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected);
    std::cout << "PASS thread, UDS, SHM, mTLS TCP, full frames through 32 MiB, pressure, expiry, lost socket, no replay\n";
}

void benchmark(Config local, Config remote, const Credentials& tls) {
    local.inline_bytes = local.max_bytes;
    local.mode = bulk_mode::inline_only;
    Peer direct(local);
    local.mode = bulk_mode::require_shm;
    Peer shm(local);
    Peer tcp(remote, {}, tls);
    std::cout << "path,bytes,n,p50_us,p99_us,sender_cpu_us_per_frame\n";
    for (std::size_t n : {MiB/16, MiB/4, MiB, 4*MiB, 16*MiB}) {
        auto src = direct.prepare(n, fill);
        auto sealed = shm.prepare(n, fill);
        auto measure = [&](const char* name, Peer& peer, const Frame& input) {
            constexpr int count = 100;
            std::vector<double> samples;
            samples.reserve(count);
            auto path = peer.path_for(n);
            for (int i = 0; i < 5; ++i) roundtrip(peer, input, path);
            auto cpu = std::clock();
            for (int i = 0; i < count; ++i) {
                auto start = Clock::now();
                roundtrip(peer, input, path);
                samples.push_back(std::chrono::duration<double, std::micro>(Clock::now()-start).count());
            }
            double cpu_us = (std::clock() - cpu) * 1e6 / CLOCKS_PER_SEC / count;
            std::ranges::sort(samples);
            std::cout << name << ',' << n << ',' << count << ',' << samples[49] << ','
                      << samples[98] << ',' << cpu_us << std::endl;
        };
        measure("grpc_uds", direct, src);
        measure("shm_staged", shm, src);
        measure("shm_sealed", shm, sealed);
        measure("grpc_tls_loopback", tcp, src);
    }
}
}  // namespace

int main(int argc, char** argv) {
    check(argc == 5);
    const std::string role = argv[1], dir = argv[3];
    auto local = load_config(argv[2], "local");
    auto remote = load_config(argv[2], "remote");
    local.target = dir + "/receiver.sock";
    remote.target = "127.0.0.1:" + std::string(argv[4]);
    auto cert = read(dir + "/cert");
    Credentials tls{cert, cert, read(dir + "/key")};
    if (role == "serve") {
        (void)reference();
        local.inline_bytes = local.max_bytes;
        Server a(local, verify), b(remote, verify, tls);
        local.target += ".plain";
        local.mode = bulk_mode::inline_only;
        Server plain(local, verify);
        std::ofstream(dir + "/ready") << "ready\n";
        while (!std::filesystem::exists(dir + "/stop") && std::filesystem::exists(dir))
            std::this_thread::sleep_for(20ms);
    } else if (role == "bench") {
        benchmark(local, remote, tls);
    } else {
        exercise(load_config(argv[2], "worker"), local, remote, tls);
    }
}
