#include <axon/task/periodic.hpp>

#include <pthread.h>
#include <signal.h>

#include <cstdlib>
#include <new>
#include <source_location>
#include <string>
#include <thread>

// Observe this executable's C++ allocations on the thread calling wait().
namespace {
thread_local std::size_t allocations{};
[[gnu::noinline]] void release(void* p) noexcept { std::free(p); }
}
void* operator new(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new(std::size_t n, std::align_val_t a) {
    ++allocations;
    void* p{};
    if (posix_memalign(&p, static_cast<std::size_t>(a), n ? n : 1)) throw std::bad_alloc{};
    return p;
}
void operator delete(void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release(p); }

namespace {
using namespace std::chrono_literals;
using Clock = axon::clock;
using axon::task::PeriodicTimer;
using Time = Clock::time_point;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("periodic check failed at line " + std::to_string(at.line()));
}

template<class Error>
void rejects(auto construct) {
    try { construct(); }
    catch (const Error&) { return; }
    throw std::runtime_error("invalid timer accepted");
}

void boundaries() {
    rejects<std::invalid_argument>([] { PeriodicTimer t(Time{}, 0ns); });
    rejects<std::invalid_argument>([] { PeriodicTimer t(Time{}, -1ns); });
    rejects<std::invalid_argument>([] { PeriodicTimer t(Time{} - 1ns, 1ms); });
    rejects<std::invalid_argument>([] { PeriodicTimer t(Time{}, 1ms, -1ns); });
    rejects<std::invalid_argument>([] { PeriodicTimer t(Time{}, 1ms, 1ms); });
    rejects<std::invalid_argument>([] { PeriodicTimer t(Time{}, 1ms, 2ms); });
    rejects<std::overflow_error>([] { PeriodicTimer t(Time::max(), 1ns); });
    PeriodicTimer end(Time{}, Clock::duration::max());
    check(end.wait().value().deadline == Time::max());
    check(end.wait() == std::unexpected(EOVERFLOW) && end.next_release() == Time::max());

    // Exact boundaries and huge overruns, independent of scheduler jitter.
    using axon::task::detail::periodic_release;
    const auto start = Time{} + 1ms;
    const auto just_before = periodic_release(start, 1ms, start, start + 1ms - 1ns).value();
    check(!just_before.skipped && just_before.scheduled == start &&
          just_before.deadline == start + 1ms);
    const auto on_boundary = periodic_release(start, 1ms, start, start + 3ms).value();
    check(on_boundary.skipped == 3 && on_boundary.scheduled == start + 3ms);
    const auto last = periodic_release(Time{}, 1ns, Time{}, Time::max() - 1ns).value();
    check(last.skipped == static_cast<std::uint64_t>((Time::max() - 1ns).time_since_epoch() / 1ns) &&
          last.deadline == Time::max());
    check(periodic_release(start, 1ns, start, Time::max()) == std::unexpected(EOVERFLOW));
}

void schedule(Clock::duration guard) {
    constexpr auto period = 1ms;
    PeriodicTimer timer(Clock::now() + 2ms, period, guard);
    for (unsigned i = 0; i < 8; ++i) {
        const auto next = timer.next_release();
        if (i == 4) std::this_thread::sleep_until(next + 3 * period);
        const auto before = allocations;
        const auto t = timer.wait();
        check(before == allocations && t.has_value());
        check(t->woke <= Clock::now() && t->scheduled <= t->woke && t->woke < t->deadline);
        check(t->resumed >= next - guard && t->resumed <= t->woke);
        if (guard == 0ns) check(t->woke == t->resumed);
        if (i == 4) check(t->skipped >= 3);
        check(t->skipped == static_cast<std::uint64_t>((t->woke - next) / period));
        check((t->scheduled - next) % period == 0ns && t->deadline == t->scheduled + period &&
              timer.next_release() == t->deadline);
    }
}

volatile sig_atomic_t signalled{};
void interrupt(int) { signalled = 1; }

void interrupted_sleep() {
    struct sigaction action{}, original{};
    action.sa_handler = interrupt;
    sigemptyset(&action.sa_mask);
    check(sigaction(SIGUSR1, &action, &original) == 0);
    std::jthread interrupter([main = pthread_self()] {
        std::this_thread::sleep_for(1ms);
        check(pthread_kill(main, SIGUSR1) == 0);
    });
    const auto first = Clock::now() + 10ms;
    PeriodicTimer timer(first, 1ms);
    const auto t = timer.wait();
    interrupter.join();
    check(sigaction(SIGUSR1, &original, nullptr) == 0);
    check(signalled && t && t->woke >= first && t->scheduled >= first);
}

void checkpoint() {
    PeriodicTimer timer(Clock::now()+1ms, 5ms, 1ms);
    const auto release = timer.wait().value();
    const auto before = allocations;
    check(timer.wait_checkpoint(release, 0ns) == std::unexpected(EINVAL));
    check(timer.wait_checkpoint(release, -1ns) == std::unexpected(EINVAL));
    check(timer.wait_checkpoint(release, 4ms) == std::unexpected(EINVAL));
    check(timer.wait_checkpoint(release, 5ms) == std::unexpected(EINVAL));
    const auto window = timer.wait_checkpoint(release, 1ms);
    check(window.has_value() && Clock::now() >= release.scheduled + 1ms);
    check(timer.next_release() == release.deadline && before == allocations);
    // A deliberately late check cannot postpone or swallow missed periods.
    std::this_thread::sleep_until(release.deadline + 5ms);
    check(timer.wait_checkpoint(release, 1ms) == false);
    const auto next = timer.wait().value();
    check(next.skipped >= 1 && next.scheduled == release.deadline + 5ms*next.skipped);
    check(timer.wait_checkpoint(release, 1ms) == std::unexpected(EINVAL));
}
}  // namespace

int main() {
    boundaries();
    schedule(0ns);
    schedule(200us);
    schedule(999999ns);
    interrupted_sleep();
    checkpoint();
}
