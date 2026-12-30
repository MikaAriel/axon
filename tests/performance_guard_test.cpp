#include <axon/performance_guard.hpp>
#include <source_location>
#include <string>

using namespace axon;

namespace {
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("performance guard check at line " + std::to_string(loc.line()));
}

void bounds() {
    for (auto options : {GuardOptions{.window = 1}, GuardOptions{.window = 1025},
                         GuardOptions{.background_credits = 1, .min_background_credits = 2}}) {
        try {
            PerformanceGuard guard(options);
            check(false);
        } catch (const std::invalid_argument&) {}
    }
    PerformanceGuard guard;
    static_assert(noexcept(guard.observe({})) && noexcept(guard.snapshot()) &&
                  noexcept(guard.try_background()) && noexcept(guard.acknowledge_retune()));
    check(!guard.snapshot().windows);
}

void rank() {
    for (unsigned window : {2, 32, 99, 100, 101, 200, 512, 1000, 1024}) {
        PerformanceGuard guard({.window = window});
        std::array<std::uint64_t, 1024> times{};
        for (unsigned phase = 0; phase < 5; ++phase) {
            unsigned n = 0;
            for (unsigned i = 0; i < window; ++i) {
                const std::uint64_t t = phase == 0 ? i : phase == 1 ? window - i : i * 257 % 1021;
                const bool reject = phase == 2 && i % 4 == 1;
                const bool fail = phase == 3 || (phase == 2 && i % 7 == 0);
                guard.observe({.elapsed_ns = t, .db_ns = t, .rejected = reject, .failed = fail});
                if (!reject && !fail) times[n++] = t;
            }
            std::sort(times.begin(), times.begin() + n);
            auto s = guard.snapshot();
            check(s.windows == phase + 1 && s.consumed_in_window == n);
            check(s.unhealthy_in_window == window - n);
            check(s.max_ns == (n ? times[n - 1] : 0));
            check(s.p99_ns == (n ? times[(99 * n - 1) / 100] : 0));
            check(s.bottleneck == (n ? Bottleneck::db : Bottleneck::unknown));
        }
    }
}

void bottlenecks() {
    PerformanceGuard guard({.window = 2});
    auto cause = [&](GuardObservation v) {
        guard.observe({.elapsed_ns = 1});
        guard.observe(v);
        return bottleneck_name(guard.snapshot().bottleneck);
    };
    check(cause({.elapsed_ns = 90, .queue_ns = 70}) == "queue");
    check(cause({.elapsed_ns = 90, .db_ns = 75, .compute_ns = 8}) == "db");
    check(cause({.elapsed_ns = 90, .inference_ns = 75}) == "inference");
    check(cause({.elapsed_ns = 90, .transfer_ns = 56}) == "transfer");
    check(cause({.elapsed_ns = 90, .queue_ns = 25, .db_ns = 20, .compute_ns = 30}) == "compute");
    check(cause({.elapsed_ns = 90, .db_ns = 10}) == "unknown");
    check(cause({.elapsed_ns = 90, .db_ns = 40, .transfer_ns = 40}) == "unknown");
    check(cause({.elapsed_ns = 90, .db_ns = 80, .compute_ns = 20}) == "unknown");
    check(cause({.elapsed_ns = UINT64_MAX, .queue_ns = UINT64_MAX, .db_ns = 1}) == "unknown");
    PerformanceGuard tail({.window = 100});
    tail.observe({.elapsed_ns = 900, .db_ns = 800});
    tail.observe({.elapsed_ns = 700, .queue_ns = 600});
    for (int i = 0; i < 98; ++i) tail.observe({.elapsed_ns = 1});
    check(tail.snapshot().bottleneck == Bottleneck::queue);
}

void credits() {
    PerformanceGuard guard({.target_ns = 100, .window = 2, .cooldown_windows = 1,
                            .background_credits = 5, .min_background_credits = 2});
    auto step = [&](std::uint64_t t) {
        const auto before = guard.snapshot();
        for (unsigned i = 0; i < before.remaining_credits; ++i) check(guard.try_background());
        check(!guard.try_background());
        guard.observe({.elapsed_ns = t});
        check(!guard.try_background() && guard.snapshot().windows == before.windows);
        guard.observe({.elapsed_ns = 70});
        return guard.snapshot();
    };
    check(step(101).background_credits == 5);
    check(step(100).background_credits == 5); // at target interrupts the streak
    check(!step(101).retune_requested);
    auto s = step(101);
    check(s.retune_requested && s.remaining_credits == 2);
    guard.acknowledge_retune();
    check(!step(101).retune_requested); // cooldown
    check(!step(101).retune_requested);
    s = step(101);
    check(s.retune_requested && s.background_credits == 2);
    check(step(89).background_credits == 2);
    check(step(90).background_credits == 2); // needs headroom to restore
    check(step(89).background_credits == 2);
    s = step(89);
    check(s.retune_requested && s.background_credits == 3);
    check(step(89).background_credits == 3);
    check(step(89).background_credits == 3);
    check(step(89).background_credits == 4);
    for (int i = 0; i < 10; ++i) s = step(89);
    check(s.retune_requested && s.background_credits == 5);
}

void missed() {
    PerformanceGuard guard({.window = 2, .cooldown_windows = 0, .background_credits = 0});
    check(!guard.try_background());
    guard.observe({.elapsed_ns = 5, .missed = true});
    guard.observe({.elapsed_ns = 99, .rejected = true});
    auto s = guard.snapshot();
    check(s.p99_ns == 5 && s.misses == 1 && s.rejections == 1 && !s.retune_requested);
    guard.observe({.missed = true, .rejected = true, .failed = true});
    guard.observe({.failed = true});
    s = guard.snapshot();
    check(s.observed == 4 && s.misses == 2 && s.rejections == 2 && s.failures == 2);
    check(!s.consumed_in_window && !s.max_ns && s.unhealthy_in_window == 2);
    check(s.retune_requested && !guard.try_background());
    guard.acknowledge_retune();
    for (int i = 0; i < 4; ++i) guard.observe({.elapsed_ns = UINT64_MAX});
    check(guard.snapshot().p99_ns == UINT64_MAX && !guard.snapshot().retune_requested);
}
} // namespace

int main() {
    bounds();
    rank();
    bottlenecks();
    credits();
    missed();
}
