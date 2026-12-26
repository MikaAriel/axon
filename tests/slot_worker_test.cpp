#include <axon/task/isolation.hpp>
#include <axon/task/slot_worker.hpp>

#include <cstdio>
#include <cstdlib>
#include <semaphore>
#include <source_location>
#include <stdexcept>

// Static TSan supplies its own global allocation operators.
#if !defined(__SANITIZE_THREAD__)
// Only count the producer's C++ allocations while its hot path is active.
namespace {
thread_local bool tracking{};
thread_local unsigned allocations{};
}

[[gnu::noinline]] void* operator new(std::size_t n) {
    if (tracking) ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
[[gnu::noinline]] void* operator new[](std::size_t n) { return ::operator new(n); }
[[gnu::noinline]] void* operator new(std::size_t n, std::align_val_t a) {
    if (tracking) ++allocations;
    void* p{};
    if (!::posix_memalign(&p, static_cast<std::size_t>(a), n ? n : 1)) return p;
    throw std::bad_alloc{};
}
[[gnu::noinline]] void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

#endif

namespace {
using namespace axon;
using namespace axon::task;
using namespace std::chrono_literals;
using Worker = SlotWorker<int, int>;

void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("slot worker check failed on line " + std::to_string(where.line()));
}
template<class E, class F> void rejects(F f) {
    try { f(); }
    catch (const E&) { return; }
    throw std::runtime_error("expected failure");
}
int increment(context, int i, SlotTicket) { return i + 1; }
SlotCompletion<int> take(Worker& worker) {
    const auto end = axon::clock::now() + 5s;
    for (;;) {
        auto c = worker.try_take();
        if (c) return *c;
        check(c.error() == status::busy && axon::clock::now() < end);
        std::this_thread::yield();
    }
}

void capacity() {
    auto budget = std::make_shared<memory::MemoryBudget>(1u << 20);
    SlotOptions options{.slots = 1, .budget = budget};
    std::size_t bytes{};
    {
        Worker w(options, increment);
        bytes = w.reserved_bytes();
        check(bytes && budget->stats().reserved_bytes == bytes);
    }
    check(budget->stats().reserved_bytes == 0);
    options.budget = std::make_shared<memory::MemoryBudget>(bytes - 1);
    rejects<std::bad_alloc>([&] { Worker w(options, increment); });
    check(!options.budget->stats().reserved_bytes && options.budget->stats().last_shortfall_bytes == 1);
    options.budget = std::make_shared<memory::MemoryBudget>(bytes);
    { Worker w(options, increment); }
    options.worker_cpu = -1;
    rejects<std::invalid_argument>([&] { Worker w(options, increment); });
    check(!options.budget->stats().reserved_bytes);
    options.worker_cpu.reset();
    options.realtime.priority = 1;
    rejects<std::invalid_argument>([&] { Worker w(options, increment); });
    check(!options.budget->stats().reserved_bytes);
    options.realtime = {.lock_pools = true, .spsc = true, .lock_queue = true};
    try {
        Worker w(options, increment);
        check(w.try_submit(context::for_timeout(5s), 1).has_value());
        check(take(w).outcome == 2);
    } catch (const std::system_error& e) {
        check(std::string_view(e.what()).contains("mlock") &&
              (e.code().value() == ENOMEM || e.code().value() == EPERM ||
               e.code().value() == EAGAIN || e.code().value() == ENOSYS));
        std::fprintf(stderr, "mlock unavailable: %s\n", e.what());
    }
    check(options.budget->stats().reserved_bytes == 0);
    rejects<std::invalid_argument>([] { Worker w({.slots = 0}, increment); });
    rejects<std::invalid_argument>([] { Worker w({.slots = SIZE_MAX}, increment); });
}

void ownership() {
    Worker w({.slots = 1}, increment);
    Worker other({}, increment);
    const auto ctx = context::for_timeout(5s);
    check(w.try_submit(context::for_timeout(0s), 1).error().reason == status::expired);
    std::stop_source source;
    source.request_stop();
    check(w.try_submit(context::for_timeout(1s, source.get_token()), 1).error().reason == status::cancelled);
    auto first = w.try_submit(ctx, 1).value();
    check(w.try_submit(ctx, 2).error().reason == status::busy);
    check(other.cancel(first).error().reason == status::invalid);
    std::jthread wrong([&] {
        check(w.try_submit(ctx, 3).error().reason == status::invalid);
        check(w.cancel(first).error().reason == status::invalid);
        check(w.try_take().error() == status::invalid);
        check(w.close().error() == status::invalid);
    });
    wrong.join();
    auto value = take(w);
    check(value.ticket == first && value.outcome == 2);
    check(w.cancel(first).error().reason == status::invalid);
    auto next = w.try_submit(ctx, 2).value();
    check(next.index == first.index && next.generation > first.generation);
    check(w.cancel(first).error().reason == status::invalid);
    check(w.close().has_value() && w.close().has_value());
    check(w.try_submit(ctx, 4).error().reason == status::closed);
    check(take(w).outcome == 3 && w.try_take().error() == status::closed);
}

void lifetime() {
    std::binary_semaphore started{0}, resume{0};
    std::atomic<unsigned> calls{};
    Worker w({.slots = 4}, [&](const context&, int input, SlotTicket) {
        ++calls;
        started.release();
        if (!resume.try_acquire_for(5s)) throw std::runtime_error("release timeout");
        return input;
    });
    auto deadline = context::for_timeout(200ms);
    const auto active = w.try_submit(deadline, 77).value();
    check(started.try_acquire_for(5s));
    const auto ctx = context::for_timeout(5s);
    const auto aborted = w.try_submit(ctx, 78).value();
    const auto expired = w.try_submit(deadline, 79).value();
    std::stop_source stop;
    const auto stopped = w.try_submit(context::for_timeout(5s, stop.get_token()), 80).value();
    stop.request_stop();
    check(w.cancel(aborted).has_value());
    std::this_thread::sleep_until(deadline.deadline);
    check(w.cancel(active).error().sent == delivery::uncertain);
    check(w.try_take().error() == status::busy && w.try_submit(ctx, 81).error().reason == status::busy);
    resume.release();
    auto c = take(w);
    check(c.ticket == active && c.outcome == 77 && c.late);
    for (auto [ticket, reason] : {std::pair{aborted, status::cancelled},
                                  std::pair{expired, status::expired},
                                  std::pair{stopped, status::cancelled}}) {
        const auto skipped = take(w);
        check(skipped.ticket == ticket && !skipped.outcome &&
              skipped.outcome.error().reason == reason && skipped.outcome.error().sent == delivery::not_sent);
    }
    check(calls == 1);
}

void reuse() {
    auto budget = std::make_shared<memory::MemoryBudget>(1u << 20);
    Worker w({.slots = 3, .budget = budget}, [](context, int i, SlotTicket t) {
        if (i < 0) throw 1;
        return i + static_cast<int>(t.index);
    });
    const auto ctx = context::for_timeout(10s);
    const auto reserved = budget->stats().reserved_bytes;
#if !defined(__SANITIZE_THREAD__)
    tracking = true;
#endif
    for (int n = 0; n < 1000; ++n) {
        for (int i = 0; i < 3; ++i) {
            auto submitted = w.try_submit(ctx, n + i);
            check(submitted && submitted->index == static_cast<unsigned>(i));
        }
        check(w.try_submit(ctx, 0).error().sent == delivery::not_sent);
        for (int i = 0; i < 3; ++i) {
            auto c = take(w);
            check(c.outcome == n + 2 * i && c.ticket.generation == static_cast<unsigned>(n + 1));
        }
    }
#if !defined(__SANITIZE_THREAD__)
    tracking = false;
    check(!allocations);
#endif
    check(budget->stats().peak_bytes == reserved);
    check(w.try_submit(ctx, -1).has_value());
    check(take(w).outcome.error().reason == status::internal);
    check(w.try_submit(ctx, 42).has_value() && take(w).outcome == 43);
}

void diagnostics() {
    using task::detail::cpu_list_contains;
    check(cpu_list_contains("0,4-7,11", 5) == true);
    check(cpu_list_contains("0,4-7,11", 8) == false);
    check(cpu_list_contains("", 0) == false);
    for (auto invalid : {"1,2-", "1,", "3-1", "(null)", "1:4", "500000000000", "-4"})
        check(!cpu_list_contains(invalid, 1).has_value());
    const auto cpus = allowed_cpus();
    const auto profile = inspect_isolation(cpus.front(), cpus.front());
    check(profile.rt.allowed && profile.helper->allowed && profile.share_core == true);
    check(profile.irq_readable <= profile.irq_visible && profile.rt.effective_irqs.size() <= profile.irq_readable);
    check(profile.rt.effective_irqs == profile.helper->effective_irqs);
    check(profile.network_irqs.empty() && !profile.network_irq_overlap.has_value());
    for (auto cpu : profile.housekeeping_cpus) check(cpu != cpus.front());
    const auto io = inspect_isolation(cpus.front(), cpus.back(), {}, "lo");
    check(!io.network_irq_overlap.has_value());
    for (auto cpu : io.housekeeping_cpus) check(cpu != cpus.front() && cpu != cpus.back());
    check(cpus == allowed_cpus());
    rejects<std::invalid_argument>([] { (void)inspect_isolation(-1); });
    rejects<std::invalid_argument>([] { (void)inspect_isolation({}, {}, "../bad"); });
    rejects<std::invalid_argument>([] { (void)inspect_isolation({}, {}, {}, "../bad"); });
}
} // namespace

int main() {
    capacity();
    ownership();
    lifetime();
    reuse();
    diagnostics();
}
