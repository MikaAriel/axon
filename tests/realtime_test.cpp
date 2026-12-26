#include <axon/memory/budget.hpp>
#include <axon/net/local.hpp>
#include <axon/task/thread.hpp>

#include "../src/net/spsc_inbox.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <limits>
#include <semaphore>
#include <source_location>
#include <stdexcept>
#include <string_view>

namespace {
using namespace axon;
using namespace axon::bulk;
using namespace std::chrono_literals;

void check(bool value, std::source_location where = std::source_location::current()) {
    if (!value) throw std::runtime_error("realtime test line " + std::to_string(where.line()));
}

Config settings() {
    Config cfg;
    cfg.target = "realtime";
    cfg.max_bytes = cfg.inline_bytes = 64;
    cfg.frame_pool = {{64, 5, 5}};
    cfg.request_slots = 5;
    cfg.queue_slots = 3;
    cfg.managed_budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    cfg.peer_cpu = task::allowed_cpus().front();
    cfg.realtime = task::RealtimeOptions{.stack_prefault_bytes = 16384, .spsc = true};
    return cfg;
}

std::size_t locked_kib() {
    auto close = [](FILE* file) { std::fclose(file); };
    std::unique_ptr<FILE, decltype(close)> status(std::fopen("/proc/self/status", "r"), close);
    if (!status) throw std::runtime_error("missing process memory information");
    char line[256];
    std::size_t value{};
    while (std::fgets(line, sizeof(line), status.get()))
        if (std::sscanf(line, "VmLck: %zu kB", &value) == 1) return value;
    throw std::runtime_error("missing VmLck");
}

// Run before any threads start. Never change the process's memlock limit.
// Some unprivileged containers deny mlock; sanitizers can also stub it out.
[[maybe_unused]] void scoped_locks() {
    const auto id = ::fork();
    check(id >= 0);
    if (id == 0) {
        try {
            const auto page = ::sysconf(_SC_PAGESIZE);
            check(page > 0);
            const auto kib = static_cast<std::size_t>(page) / 1024;
            auto cfg = settings();
            auto& rt = *cfg.realtime;
            rt.stack_prefault_bytes = static_cast<std::size_t>(page);
            for (unsigned mode : {1u, 2u, 4u, 7u}) {
                rt.lock_stack = mode & 1;
                rt.lock_pools = mode & 2;
                rt.lock_queue = mode & 4;
                const auto before = locked_kib();
                {
                    LocalPeer peer(cfg, [](context, Bytes bytes) { return bytes.size(); });
                    auto f = peer.ask(context::for_timeout(2s), peer.prepare(8, [](auto) {})).value();
                    check(f.get().value().reply == 8);
                    const auto during = locked_kib();
                    const auto minimum = kib * (rt.lock_stack + 2 * rt.lock_pools + rt.lock_queue);
                    check(during >= before + minimum);
                    std::fprintf(stderr, "mlock mask %u locked %zu KiB\n", mode, during - before);
                }
                check(locked_kib() == before && cfg.managed_budget->stats().reserved_bytes == 0);
            }
        } catch (const std::system_error& error) {
            std::fprintf(stderr, "worker lock error: %s\n", error.what());
            const int code = error.code().value();
            if (std::string_view(error.what()).find("mlock") != std::string_view::npos &&
                (code == EPERM || code == ENOMEM || code == EAGAIN || code == ENOSYS))
                ::_exit(77);
            ::_exit(1);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "worker lock test: %s\n", error.what());
            ::_exit(1);
        }
        ::_exit(0);
    }
    int child{};
    while (::waitpid(id, &child, 0) != id) check(errno == EINTR);
    check(WIFEXITED(child));
    if (WEXITSTATUS(child) == 77) std::fprintf(stderr, "skipped unavailable mlock\n");
    else check(WEXITSTATUS(child) == 0);
}

void startup() {
    const auto unchanged = task::allowed_cpus();
    const auto scheduler = sched_getscheduler(0);
    auto cfg = settings();
    auto reject = [&](auto change) {
        auto invalid = cfg;
        change(invalid);
        bool failed = false;
        try { LocalPeer unused(invalid, [](context, Bytes) { return 0; }); }
        catch (const std::invalid_argument&) { failed = true; }
        check(failed && cfg.managed_budget->stats().reserved_bytes == 0);
    };
    reject([](auto& c) { c.frame_pool.clear(); });
    reject([](auto& c) { --c.frame_pool.front().initial; });
    reject([](auto& c) { c.request_slots = 0; });
    reject([](auto& c) { c.realtime->priority = 1; });
    reject([](auto& c) { c.realtime->scheduler = task::Scheduler::fifo; });
    reject([](auto& c) {
        c.realtime->scheduler = task::Scheduler::rr;
        c.realtime->priority = sched_get_priority_max(SCHED_RR) + 1;
    });
    reject([](auto& c) { c.realtime->stack_prefault_bytes = 0; c.realtime->lock_stack = true; });
    reject([](auto& c) { c.realtime->spsc = false; c.realtime->lock_queue = true; });
    reject([](auto& c) { c.realtime->stack_prefault_bytes = std::numeric_limits<std::size_t>::max(); });
    reject([](auto& c) { c.peer_cpu = std::numeric_limits<int>::max(); });
    if (!task::realtime_kernel()) {
        auto strict = cfg;
        strict.realtime->require_rt_kernel = true;
        bool failed = false;
        try { local::validate(strict); } catch (const std::runtime_error&) { failed = true; }
        check(failed);
    }
    // Validate the RT ranges without attempting any privileged scheduling.
    for (auto policy : {task::Scheduler::fifo, task::Scheduler::rr})
        task::validate_realtime({.scheduler = policy, .priority = 1});
    for (const bool spsc : {false, true}) {
        cfg.realtime->spsc = spsc;
        LocalPeer peer(cfg, [&](context, Bytes) {
            sched_param priority{};
            return task::allowed_cpus() == std::vector<int>{*cfg.peer_cpu} &&
                   sched_getscheduler(0) == SCHED_OTHER && sched_getparam(0, &priority) == 0 &&
                   priority.sched_priority == 0;
        });
        auto pending = peer.ask(context::for_timeout(2s), peer.prepare(1, [](auto) {})).value();
        check(pending.get().value().reply == 1);
        auto stats = peer.realtime_stats();
        check(stats.enabled && stats.options == *cfg.realtime && stats.pinned_cpu == *cfg.peer_cpu);
        check(stats.submitted == 1 && stats.completed == 1);
        check(!peer.diagnostics().dispatched);
    }
    check(cfg.managed_budget->stats().reserved_bytes == 0);
    check(unchanged == task::allowed_cpus() && scheduler == sched_getscheduler(0));
}

void deadlines_and_full_queue() {
    auto cfg = settings();
    std::binary_semaphore entered(0), resume(0);
    std::atomic<int> calls{};
    LocalPeer peer(cfg, [&](context, Bytes) {
        if (++calls == 1) {
            entered.release();
            if (!resume.try_acquire_for(5s)) return 0;
        }
        return 7;
    });
    auto frame = [&] { return peer.prepare(16, [](auto) {}); };
    auto ctx = [] { return context::for_timeout(5s); };
    auto running = peer.ask(ctx(), frame()).value();
    check(entered.try_acquire_for(5s));
    const auto short_request = context::for_timeout(80ms);
    auto expired = peer.ask(short_request, frame()).value();
    std::stop_source cancel;
    auto cancelled = peer.ask(context::for_timeout(5s, cancel.get_token()), frame()).value();
    auto accepted = peer.ask(ctx(), frame()).value();
    auto held = frame();
    auto full = peer.ask(ctx(), std::move(held));
    check(!full && full.error().reason == status::busy && full.error().sent == delivery::not_sent);
    check(held.bytes().size() == 16 && peer.request_pool_stats()->in_use_blocks == 4);
    auto invalid = peer.ask({}, std::move(held));
    check(!invalid && invalid.error().reason == status::expired);
    bool rejected = false;
    std::jthread sender([&] {
        auto other = peer.send(ctx(), std::move(held));
        rejected = !other && other.error().reason == status::invalid;
    });
    sender.join();
    check(rejected && held.bytes().size() == 16);
    cancel.request_stop();
    peer.close();
    auto closed = peer.send(ctx(), std::move(held));
    check(!closed && closed.error().reason == status::closed && held.bytes().size() == 16);
    std::this_thread::sleep_until(short_request.deadline);
    resume.release();
    check(running.get().value().reply == 7);
    const auto timeout = expired.get(), stopped = cancelled.get();
    check(!timeout && timeout.error().reason == status::expired && timeout.error().sent == delivery::not_sent);
    check(!stopped && stopped.error().reason == status::cancelled && stopped.error().sent == delivery::not_sent);
    check(accepted.get().value().reply == 7 && calls == 2);
    auto stats = peer.realtime_stats();
    check(stats.expired == 2 && stats.cancelled == 1 && stats.late_replies == 0);
    check(stats.busy == 1 && stats.wrong_producer == 1);
    check(stats.queue_full == 1 && !stats.request_exhausted);
    check(stats.submitted == 4 && stats.completed == 4 && stats.max_queue_ns && stats.max_dispatch_ns);
}

void request_exhaustion() {
    auto cfg = settings();
    cfg.request_slots = 1;
    std::binary_semaphore advanced(0);
    LocalPeer peer(cfg, [&](context, Bytes data) {
        if (data.size() == 1) advanced.release();
        return 1;
    });
    auto ctx = [] { return context::for_timeout(2s); };
    auto first = peer.ask(ctx(), peer.prepare(2, [](auto) {})).value();
    // A ready future can wake the caller before the worker has dropped
    // its promise. Advance the worker so only the retained future owns it.
    check(peer.send(ctx(), peer.prepare(1, [](auto) {})).has_value());
    check(advanced.try_acquire_for(2s));
    auto held = peer.prepare(2, [](auto) {});
    auto denied = peer.ask(ctx(), std::move(held));
    check(!denied && denied.error().reason == status::busy && held.bytes().size() == 2);
    check(first.get().value().reply == 1);
    check(peer.ask(ctx(), std::move(held)).value().get().value().reply == 1);
    const auto stats = peer.realtime_stats();
    check(stats.submitted == 3 && stats.completed == 3 && stats.busy == 1);
    check(stats.request_exhausted == 1 && !stats.queue_full);
}

void late_reply() {
    auto cfg = settings();
    LocalPeer peer(cfg, [](context ctx, Bytes) {
        std::this_thread::sleep_until(ctx.deadline);
        return 7;
    });
    auto request = peer.ask(context::for_timeout(100ms), peer.prepare(4, [](auto) {})).value();
    auto response = request.get();
    check(!response && response.error().reason == status::expired && response.error().sent == delivery::replied);
    check(peer.realtime_stats().late_replies == 1);
}

void ring() {
    // Exercise arbitrary capacity, exact byte limits and repeated wraparound.
    using Inbox = axon::bulk::detail::SpscInbox<unsigned>;
    Inbox inbox(3, 10);
    check(inbox.try_send(0, 8).has_value());
    check(inbox.try_send(1, 3).error() == status::busy);
    check(inbox.try_send(1, 11).error() == status::invalid);
    check(inbox.try_send(1, 2).has_value());
    check(inbox.receive().value() == 0 && inbox.receive().value() == 1);
    constexpr unsigned count = 10000;
    std::jthread worker([&] {
        for (unsigned i = 0; i < count; ++i) check(inbox.receive().value() == i);
        check(inbox.receive().error() == status::closed);
    });
    for (unsigned i = 0; i < count; ++i)
        while (!inbox.try_send(unsigned(i), 3)) std::this_thread::yield();
    inbox.close();
    worker.join();
    check(inbox.try_send(1, 1).error() == status::closed);

    // An OS thread ID can be reused after its owner exits.
    std::unique_ptr<Inbox> orphan;
    std::jthread([&] { orphan = std::make_unique<Inbox>(1, 1); }).join();
    std::jthread([&] {
        Inbox other(1, 1);
        check(other.on_producer() && !orphan->on_producer());
        check(orphan->try_send(1, 1).error() == status::invalid);
    }).join();
}

void close_race() {
    using Inbox = axon::bulk::detail::SpscInbox<std::unique_ptr<int>>;
    for (int i = 0; i < 48; ++i) {
        Inbox inbox(1, 1);
        auto payload = std::make_unique<int>(i);
        std::binary_semaphore ready(0);
        std::jthread closer([&] {
            ready.release();
            inbox.close();
        });
        ready.acquire();
        const auto sent = inbox.try_send(std::move(payload), 1);
        closer.join();
        if (sent) check(!payload && *inbox.receive().value() == i);
        else check(sent.error() == status::closed && payload && *payload == i);
        check(inbox.receive().error() == status::closed);
    }
}
} // namespace

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define AXON_TEST_STUB_MLOCK 1
#endif
#endif

int main() {
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__) && !defined(AXON_TEST_STUB_MLOCK)
    scoped_locks();
#endif
    startup();
    deadlines_and_full_queue();
    request_exhaustion();
    late_reply();
    ring();
    close_race();
}
