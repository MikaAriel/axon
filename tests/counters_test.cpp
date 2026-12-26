#include <axon/counters.hpp>

#include <cerrno>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace axon::counters;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_records() {
    const auto sample = [](std::uint64_t count, std::uint64_t enabled, std::uint64_t ran) {
        const std::uint64_t record[]{count, enabled, ran};
        return detail::decode("cycles", record);
    };
    const auto zero = sample(0, 300, 300);
    check(zero.raw == 0 && zero.scaled() == 0 && zero.status() == "counted", "real zero");
    const auto multiplexed = sample(5, 150, 100);
    check(multiplexed.raw == 5 && multiplexed.scaled() == 7.5 &&
          multiplexed.status() == "multiplexed", "multiplexed estimate");
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    check(sample(max, 2, 1).scaled() > max, "overflow during scaling");
    const auto unscheduled = sample(0, 100, 0);
    check(!unscheduled.raw && !unscheduled.scaled() && unscheduled.enabled_ns == 100 &&
          unscheduled.status() == "unscheduled", "PMU did not run");
    check(sample(42, 0, 0).status() == "unscheduled", "zero enabled time");
    check(sample(1, 99, 100).error == EIO && !sample(1, 99, 100).scaled(), "malformed times");
    const std::uint64_t partial[]{77, 9};
    check(detail::decode("cycles", partial).error == EIO, "short read");
    for (int error : {EACCES, EPERM, ENOSYS, EOPNOTSUPP, ENODEV, ENOENT, EMFILE}) {
        auto denied = detail::decode("cycles", {}, error);
        auto expected = (error == EACCES || error == EPERM) ? "denied" :
                        error == EMFILE ? "error" : "unsupported";
        check(!denied.raw && !denied.scaled() && denied.error == error &&
              denied.status() == expected, "lost event error");
    }
}
}  // namespace

int main() {
    test_records();
    int calls = 0;
    auto timing = measure([&] { ++calls; }, false);
    for (const auto& e : timing.events)
        check(!e.scaled() && e.status() == "disabled", "unexpected counter in timing-only mode");
    auto report = measure([&] { ++calls; });
    check(calls == 2, "work must run once regardless of PMU support");
    unsigned counted = 0;
    for (const auto& e : report.events) {
        check(!e.event.empty(), "missing event");
        if (e.raw) {
            check(e.scaled() && !e.error && e.running_ns && e.running_ns <= e.enabled_ns,
                  "invalid count");
            ++counted;
        } else check(!e.scaled() && (e.error || !e.running_ns), "missing count became zero");
    }
    bool propagated = false;
    try { (void)measure([] { throw std::runtime_error("work failed"); }); }
    catch (const std::runtime_error&) { propagated = true; }
    check(propagated, "callback exception swallowed");
    std::cout << "PASS PMU decoder and timing, " << counted << "/6 real events counted\n";
}
