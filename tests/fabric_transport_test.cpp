#include <axon/fabric_transport.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace axon;
using namespace axon::fabric;
using namespace std::chrono_literals;
using Data = std::vector<std::byte>;
using S = RequestState;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("fabric transport line " + std::to_string(at.line()));
}
context deadline() { return context::for_timeout(5s); }

struct Directory {
    std::string path = (std::filesystem::temp_directory_path() / "axon-fabric-XXXXXX").string();
    Directory() { check(::mkdtemp(path.data()) != nullptr); }
    ~Directory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

template<class F> void refused(F f, std::string_view reason = {}) {
    try { f(); }
    catch (const std::invalid_argument& e) {
        check(reason.empty() || e.what() == reason);
        return;
    }
    check(false);
}

void admission(TransportOptions opts) {
    const auto log = std::make_shared<RequestJournal>(1, 16);
    auto run = [](context, RequestId, bulk::Bytes) { return Data{}; };
    auto bad = opts;
    bad.authorized = false;
    refused([&] { FabricTransport client(bad); });
    refused([&] { FabricServer server(bad, log, run); });
    bad = opts;
    bad.endpoint.transport = bulk::Transport::grpc;
    // No TCP address or certificate is needed. Credentials are checked
    // before target parsing and before attempting network access.
    refused([&] { FabricTransport client(bad); }, "fabric TCP requires mutual TLS");
    refused([&] { FabricServer server(bad, log, run); }, "fabric TCP requires mutual TLS");
    bad = opts;
    bad.endpoint.mode = net::bulk_mode::require_shm;
    refused([&] { FabricTransport client(bad); });
    bad = opts;
    bad.lease = 0;
    refused([&] { FabricTransport client(bad); });
    bad = opts;
    bad.max_result_bytes = 4097;
    refused([&] { FabricServer server(bad, log, run); });
}

void round_trip(TransportOptions opts) {
    const auto log = std::make_shared<RequestJournal>(8, 24);
    std::atomic<unsigned> calls{};
    std::promise<void> entered, release;
    auto resume = release.get_future();
    Data input(32768, std::byte{255});
    for (unsigned i = 8; i < 19; ++i) input[i] = std::byte(i + 32);
    const Data expected(input.begin(), input.begin() + 19);
    FabricServer server(opts, log, [&](context, RequestId key, bulk::Bytes payload) -> Data {
        ++calls;
        check(std::ranges::equal(input, payload));
        if (key.id == 2) return Data(33); // result limit
        if (key.id == 3) throw std::runtime_error("callback failed");
        if (key.id == 4) return Data(25); // journal budget
        if (key.id == 5) return {};
        if (key.id == 6) {
            entered.set_value();
            check(resume.wait_for(5s) == std::future_status::ready);
        }
        return Data(payload.begin(), payload.begin() + 19);
    });
    FabricTransport peer(opts);
    const auto id = [&](std::uint64_t n) { return ticket({n, opts.lease}, input); };
    const auto first = id(1);
    auto changed = input;
    changed[0] = std::byte{42};
    check(!peer.submit(deadline(), first, changed));
    check(!peer.submit(deadline(), ticket({1, opts.lease + 1}, input), input));
    check(!peer.submit({}, first, input));
    check(!peer.fallback(deadline(), first, input, {status::unavailable, delivery::uncertain}));
    check(!peer.fallback(deadline(), first, input, {status::busy, delivery::replied}));
    check(!peer.fallback(deadline(), first, input, {status::cancelled, delivery::not_sent}));
    check(!calls && !peer.diagnostics().dispatched);
    check(peer.lookup(deadline(), first) == S::missing);
    check(!peer.ack(deadline(), first));
    check(peer.fallback(deadline(), first, input, {status::unavailable, delivery::not_sent}) == S::completed);
    check(peer.submit(deadline(), first, input) == S::completed && calls == 1);
    check(peer.fetch(deadline(), first).value() == expected);
    const auto collision = ticket(first.request, changed);
    check(!peer.submit(deadline(), collision, changed) && !peer.ack(deadline(), collision));
    check(peer.lookup(deadline(), first) == S::completed && calls == 1);
    check(log->result_budget().reserved_bytes == expected.size());
    auto small = opts;
    small.max_result_bytes = 16;
    FabricTransport restricted(small);
    check(!restricted.fetch(deadline(), first));
    check(peer.ack(deadline(), first) == S::acknowledged);
    check(peer.ack(deadline(), first) == S::acknowledged && !log->result_budget().reserved_bytes);
    check(!peer.fetch(deadline(), first));
    check(peer.submit(deadline(), first, input) == S::acknowledged && calls == 1);

    for (unsigned i = 2; i <= 4; ++i) {
        check(peer.submit(deadline(), id(i), input) == S::failed);
        check(peer.submit(deadline(), id(i), input) == S::failed && calls == i);
        check(peer.ack(deadline(), id(i)) == S::acknowledged);
    }
    check(peer.submit(deadline(), id(5), input) == S::completed);
    check(peer.fetch(deadline(), id(5)).value().empty());
    check(peer.ack(deadline(), id(5)) == S::acknowledged);

    // Cancel after the receiver has the permit. The result remains available
    // for reconciliation even when the original RPC returns no answer.
    std::stop_source stop;
    auto pending = std::async(std::launch::async, [&] {
        return peer.submit(context::for_timeout(5s, stop.get_token()), id(6), input);
    });
    check(entered.get_future().wait_for(3s) == std::future_status::ready);
    stop.request_stop();
    const auto cancelled = pending.get();
    check(!cancelled && cancelled.error().sent == delivery::uncertain);
    check(!peer.fallback(deadline(), id(6), input, cancelled.error()));
    check(peer.lookup(deadline(), id(6)) == S::submitted);
    release.set_value();
    const auto wait = deadline();
    while (peer.lookup(wait, id(6)).value() == S::submitted)
        std::this_thread::sleep_for(1ms);
    check(peer.fetch(deadline(), id(6)).value() == expected && calls == 6);
    check(peer.ack(deadline(), id(6)) == S::acknowledged);
    log->retire(opts.lease);
    check(peer.lookup(deadline(), id(6)) == S::retired);
    check(!peer.submit(deadline(), id(7), input) && calls == 6);
    auto stats = peer.diagnostics();
    check(stats.inline_uds > 0 && !stats.inline_rpc && !stats.rdma && !stats.shm_direct && !stats.shm_copied);
}
}  // namespace

int main() {
    Directory directory;
    TransportOptions opts;
    opts.endpoint.transport = axon::bulk::Transport::grpc_uds;
    opts.endpoint.target = directory.path + "/control.sock";
    opts.endpoint.trace_transfers = true;
    opts.authorized = true;
    opts.lease = 123;
    opts.max_result_bytes = 32;
    admission(opts);
    round_trip(opts);
}
