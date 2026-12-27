#include <axon/counters.hpp>

#include <cerrno>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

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

void test_groups() {
    const std::uint64_t words[]{2, 120, 60, 200, 0};
    const auto pair = detail::decode_group(Pair::l1d, words);
    check(pair[0].event == "L1-dcache-loads" && pair[0].scaled() == 400 &&
          pair[1].event == "L1-dcache-load-misses" && pair[1].raw == 0 &&
          pair[1].scaled() == 0, "group order and scaling");
    const std::uint64_t short_group[]{1, 30, 30, 5, 0};
    const std::uint64_t invalid_time[]{2, 0, 30, 5, 0};
    for (const auto& invalid : {detail::decode_group(Pair::cache, short_group),
                               detail::decode_group(Pair::cpu, invalid_time),
                               detail::decode_group(Pair::l1d, std::span(words).first(4))})
        for (const auto& e : invalid)
            check(e.error == EIO && !e.raw, "group rejected as a whole");
    for (const auto& e : detail::decode_group(Pair::cpu, {}, EINVAL))
        check(e.error == EINVAL && !e.scaled(), "group lost user filter error");
    bool rejected = false;
    try { (void)measure_group([] {}, static_cast<Pair>(99)); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "invalid group accepted");
}
}  // namespace

int main(int argc, char** argv) {
    const bool hardware = argc == 2 && std::string_view(argv[1]) == "--pmu";
    check(argc == 1 || hardware, "usage: axon_counters_test [--pmu]");
    test_records();
    test_groups();
    int calls = 0;
    auto timing = measure([&] { ++calls; }, false);
    for (const auto& e : timing.events)
        check(!e.scaled() && e.status() == "disabled", "unexpected counter in timing-only mode");
    check(calls == 1, "work must run once");
    bool propagated = false;
    try { (void)measure([] { throw std::runtime_error("work failed"); }, hardware); }
    catch (const std::runtime_error&) { propagated = true; }
    check(propagated, "callback exception swallowed");
    if (!hardware) {
        std::cout << "PASS PMU decoders and timing without hardware access\n";
        return 0;
    }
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
    for (auto pair : {Pair::cpu, Pair::l1d, Pair::cache}) {
        const auto result = measure_group([&] { ++calls; }, pair);
        const auto& a = result.events[0];
        const auto& b = result.events[1];
        check(!a.event.empty() && !b.event.empty() && a.error == b.error &&
              a.enabled_ns == b.enabled_ns && a.running_ns == b.running_ns &&
              a.raw.has_value() == b.raw.has_value(), "inconsistent counter group");
        check(result.events[2].status() == "disabled", "unused member");
    }
    check(calls == 5, "each counter group should call work once");
    std::cout << "PASS PMU decoder and timing, " << counted << "/6 real events counted\n";
}
