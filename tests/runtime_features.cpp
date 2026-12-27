#include <axon/memory.hpp>
#include <axon/runtime.hpp>
#include <axon/task/slot_worker.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <optional>
#include <semaphore>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
using namespace axon;
using memory::MemoryBudget;
using memory::Pool;
using Worker = task::SlotWorker<int, int>;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<class F> void expect_shortage(F attempt) {
    try { attempt(); }
    catch (const std::bad_alloc&) { return; }
    throw std::runtime_error("reservation unexpectedly succeeded");
}

void pool_lock_rollback() {
    auto budget = std::make_shared<MemoryBudget>(1 << 20);
    Pool pool({{64, 1, 1}, {128, 1, 1}}, budget);
    const auto initial = budget->stats();
    // Leave space for the temporary payload, but no mapping metadata.
    auto pressure = budget->reserve(initial.limit_bytes - initial.reserved_bytes - pool.stats().reserved_bytes);
    const auto before = budget->stats().reserved_bytes;
    expect_shortage([&] { pool.lock_pages(); });
    const auto after = budget->stats();
    check(after.reserved_bytes == before && after.failures == 1, "lock rollback leaked a charge");
    auto small = pool.try_acquire(64).value();
    auto large = pool.try_acquire(128).value();
    small.bytes().back() = std::byte{7};
    check(large.bytes().back() == std::byte{} && pool.stats().in_use_bytes == 192,
          "pool unusable after lock failure");
}

void pool_remote_reuse() {
    auto budget = std::make_shared<MemoryBudget>(1 << 20);
    auto pool = Pool::local({{64, 2, 3}}, budget);
    auto held = pool.try_frame(64, [](auto b) { b.back() = std::byte{7}; }).value();
    const auto* address = held.bytes().data();
    auto pressure = budget->reserve(budget->stats().limit_bytes - budget->stats().reserved_bytes);
    std::array<std::optional<memory::Buffer>, 2> out;
    check(pool.try_acquire_batch(64, out) == std::unexpected(status::internal) && !out[0] && !out[1],
          "partially granted a batch under budget pressure");
    check(held.bytes().back() == std::byte{7} && pool.stats().in_use_blocks == 1,
          "failed growth disturbed an outstanding lease");
    std::jthread([last = std::move(held)]() mutable { last = {}; }).join();
    pool.try_acquire_batch(64, out).value();
    check((out[0]->bytes().data() == address || out[1]->bytes().data() == address) &&
          out[0]->bytes().data() != out[1]->bytes().data(), "lost returned block");
    for (auto& b : out)
        check(std::ranges::all_of(b->bytes(), [](auto v) { return v == std::byte{}; }), "stale bytes");
    pool.release_batch(out).value();
    const auto s = pool.stats();
    check(!s.in_use_blocks && !s.growths && s.remote_returns == 1 && s.return_batches == 1 &&
          budget->stats().failures == 1, "retry did not reuse the remote return");
}

task::SlotCompletion<int> take(Worker& worker) {
    for (;;) {
        auto c = worker.try_take();
        if (c) return *c;
        check(c.error() == status::busy, "closed before draining all accepted tickets");
        std::this_thread::yield();
    }
}

void slot_close_drain() {
    std::binary_semaphore gate{0};
    int calls = 0;
    Worker worker({.slots = 3}, [&](context, int n, task::SlotTicket) {
        if (n == 1) gate.acquire();
        ++calls;
        return n;
    });
    const context ctx{axon::clock::time_point::max()};
    // The first callback prevents dispatch of both later requests until close.
    auto a = worker.try_submit(ctx, 1);
    auto b = worker.try_submit(ctx, 2);
    auto c = worker.try_submit(ctx, 3);
    const bool cancelled = b && worker.cancel(*b) && worker.cancel(*b);
    auto closed = worker.close();
    auto extra = worker.try_submit(ctx, 4);
    auto pending = worker.try_take();
    gate.release();
    check(a && b && c && cancelled && closed && !extra && extra.error().reason == status::closed &&
          !pending && pending.error() == status::busy, "closed ring discarded in-flight work");
    auto first = take(worker), skipped = take(worker), last = take(worker);
    check(first.ticket == *a && first.outcome == 1 && last.ticket == *c && last.outcome == 3,
          "wrong FIFO order or payload during close");
    check(skipped.ticket == *b && !skipped.outcome && skipped.outcome.error().reason == status::cancelled &&
          skipped.outcome.error().sent == delivery::not_sent && calls == 2, "cancelled ticket executed");
    check(worker.try_take() == std::unexpected(status::closed), "drained ring stayed open");
}

#ifdef AXON_HAS_BULK
void network_policy() {
    auto budget = std::make_shared<MemoryBudget>(1 << 20);
    bulk::Config remote{.transport = bulk::Transport::grpc, .target = "192.0.2.1:1234"};
    remote.queue_slots = 4;
    remote.request_slots = 3;
    for (auto profile : {Profile::embedded, Profile::latency, Profile::balanced, Profile::throughput}) {
        Runtime rt({.profile = profile, .managed_budget = budget, .numeric_only = true});
        const auto& p = rt.initialize();
        auto serial = rt.network_config(remote);
        check(serial.rpc_channels == 1 && serial.managed_budget == budget, "unexpected default client policy");
        const std::size_t limit = profile == Profile::throughput ? 3 : profile == Profile::balanced ? 2 : 1;
        auto tuned = rt.network_config(remote, 8);
        check(tuned.rpc_channels == std::min(limit, p.cpu_limit), "channel limits ignored");
        auto fixed = remote;
        fixed.rpc_channels = 2;
        check(rt.network_config(fixed).rpc_channels == 2, "explicit channel count changed");
        fixed.managed_budget = std::make_shared<MemoryBudget>(1 << 20);
        bool rejected = false;
        try { (void)rt.network_config(fixed); } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "conflicting budget accepted");
    }
}
#endif

void slot_budget_recovery() {
    auto echo = [](context, int n, task::SlotTicket) { return n; };
    const auto bytes = Worker({}, echo).reserved_bytes();
    auto budget = std::make_shared<MemoryBudget>(bytes + (1 << 20));
    // A frozen frame outlives its pool and competes with both ring mappings.
    auto frame = Pool({{64, 1, 1}}, budget).try_frame(1, [](auto) {}).value();
    auto pressure = budget->reserve(budget->stats().limit_bytes - budget->stats().reserved_bytes - bytes + 1);
    const auto before = budget->stats().reserved_bytes;
    expect_shortage([&] { Worker rejected({.budget = budget}, echo); });
    check(budget->stats().reserved_bytes == before && budget->stats().last_shortfall_bytes == 1,
          "partial ring allocation leaked");
    frame = {};
    {
        Worker worker({.budget = budget}, echo);
        const auto t = worker.try_submit({axon::clock::time_point::max()}, 9).value();
        auto c = take(worker);
        check(c.ticket == t && c.outcome == 9, "worker failed after budget recovered");
    }
    check(budget->stats().reserved_bytes == pressure.bytes(), "ring or frame charge survived teardown");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    const std::string_view name = argv[1];
    if (name == "pool_lock_rollback") pool_lock_rollback();
#ifdef AXON_HAS_BULK
    else if (name == "network_policy") network_policy();
#endif
    else if (name == "pool_remote_reuse") pool_remote_reuse();
    else if (name == "slot_close_drain") slot_close_drain();
    else if (name == "slot_budget_recovery") slot_budget_recovery();
    else return 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s failed: %s\n", argv[1], e.what());
    return 1;
}
