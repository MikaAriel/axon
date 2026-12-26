#include <axon/memory/budget.hpp>
#include <axon/net/local.hpp>

#include <latch>
#include <source_location>
#include <stdexcept>

#if !defined(AXON_HAS_LOCAL) || defined(AXON_HAS_BULK)
#error "Linking only axon::local must expose only local endpoints"
#endif

namespace {
using namespace axon;
using namespace axon::bulk;
using namespace std::chrono_literals;

void check(bool value, std::source_location line = std::source_location::current()) {
    if (!value) throw std::runtime_error("local peer line " + std::to_string(line.line()));
}
context ctx() { return {axon::clock::now() + 5s}; }
void fill(std::span<std::byte> bytes) { bytes.front() = std::byte{3}; }
std::uint64_t read_byte(context, Bytes bytes) { return std::to_integer<unsigned>(bytes.front()); }

void limits() {
    Config cfg;
    cfg.target = "board";
    cfg.queue_slots = 1;
    cfg.request_slots = 3;
    cfg.frame_pool = {{1024, 3, 3}};
    cfg.trace_transfers = true;
    validate(cfg);
    auto budget = cfg.managed_budget = std::make_shared<memory::MemoryBudget>(64 * 1024);
    Pending retained;
    Frame held;
    {
        std::latch entered(1), release(1);
        LocalPeer peer(cfg, [&](context ctx, Bytes input) {
            if (entered.try_wait()) return read_byte(ctx, input) + 1;
            entered.count_down();
            release.wait();
            return read_byte(ctx, input);
        });
        auto first = peer.ask(ctx(), peer.prepare(16, fill)).value();
        entered.wait();
        retained = peer.ask(ctx(), peer.prepare(16, fill)).value();
        held = peer.prepare(16, fill);
        auto busy = peer.ask(ctx(), std::move(held));
        check(!busy && busy.error().reason == status::busy && held.bytes().size() == 16);
        auto full = peer.try_prepare(16, fill);
        check(!full && full.error() == status::busy);
        peer.close();
        auto closed = peer.send(ctx(), std::move(held));
        check(!closed && closed.error().reason == status::closed && held.bytes().size() == 16);
        release.count_down();
        check(first.get().value().reply == 3);
        retained.wait();
        const auto stats = peer.diagnostics();
        check(stats.dispatched == 2 && stats.local == 2 && stats.copy_bytes == 0 && !stats.failed);
    }
    // Request and frame storage remain independently pinned across worker shutdown.
    auto charged = budget->stats().reserved_bytes;
    check(charged && retained.get().value().reply == 4);
    check(budget->stats().reserved_bytes < charged && held.bytes().front() == std::byte{3});
    held = {};
    check(!budget->stats().reserved_bytes);
}

void unpooled() {
    Config cfg;
    cfg.target = "board";
    cfg.queue_slots = 1;
    cfg.request_slots = 1;
    auto budget = cfg.managed_budget = std::make_shared<memory::MemoryBudget>(16384);
    Frame retained;
    {
        LocalPeer peer(cfg, read_byte);
        auto denied = peer.try_prepare(16384, fill);
        check(!denied && denied.error() == status::busy);
        auto first = peer.ask(ctx(), peer.prepare(1, fill)).value();
        first.wait();
        retained = peer.prepare(128, fill);
        auto full = peer.ask(ctx(), std::move(retained));
        check(!full && full.error().reason == status::busy);
        check(first.get().value().reply == 3);
        auto expired = peer.ask({axon::clock::now()}, std::move(retained));
        check(!expired && expired.error().reason == status::expired);
        std::stop_source stop;
        stop.request_stop();
        auto cancelled = peer.ask({ctx().deadline, stop.get_token()}, std::move(retained));
        check(!cancelled && cancelled.error().reason == status::cancelled);
        check(!peer.diagnostics().dispatched);
    }
    check(retained.bytes().size() == 128 && budget->stats().reserved_bytes > 128);
    retained = {};
    check(!budget->stats().reserved_bytes);
    cfg.request_slots = 0;
    Pending future;
    {
        LocalPeer peer(cfg, read_byte);
        const auto baseline = budget->stats().reserved_bytes;
        bool propagated = false;
        try {
            (void)peer.try_prepare(42, [](auto) { throw std::bad_alloc{}; });
        } catch (const std::bad_alloc&) { propagated = true; }
        check(propagated && budget->stats().reserved_bytes == baseline);
        Frame frame = peer.prepare(42, fill);
        auto remaining = budget->reserve(budget->stats().limit_bytes - budget->stats().reserved_bytes);
        auto denied = peer.ask(ctx(), std::move(frame));
        check(!denied && denied.error().reason == status::busy && frame.bytes().size() == 42);
        remaining.reset();
        future = peer.ask(ctx(), std::move(frame)).value();
    }
    check(budget->stats().reserved_bytes > 0 && future.get().value().reply == 3);
    check(!budget->stats().reserved_bytes);
    cfg.transport = Transport::grpc;
    cfg.target = "192.0.2.1:1234";
    try { validate(cfg); check(false); }
    catch (const std::invalid_argument&) {}
    try { LocalPeer peer(cfg, read_byte); check(false); }
    catch (const std::invalid_argument&) {}
}
}

int main() { limits(); unpooled(); }
