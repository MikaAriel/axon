#include <axon/task.hpp>

#include <sched.h>

#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using namespace axon::task;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool rejected(int id) {
    bool ran = false;
    try {
        auto worker = start_thread([&] { ran = true; }, id);
    } catch (const std::invalid_argument&) {
        return !ran;
    }
    return false;
}
}  // namespace

int main() {
    const auto initial = allowed_cpus();
    check(!initial.empty(), "expected at least one CPU");
    const int cpu = initial.back();
    std::vector<int> inherited;
    auto ordinary = start_thread([&] { inherited = allowed_cpus(); });
    ordinary.join();
    check(inherited == initial, "default thread did not inherit the caller mask");

    int running_on = -1;
    bool outside_rejected = false, stop_seen = false;
    auto worker = start_thread([&, token = std::make_unique<int>(cpu)](std::stop_token stop) {
        running_on = sched_getcpu();
        inherited = allowed_cpus();
        // A request may be legal in the enclosing cgroup but outside the
        // creator's narrower mask. Neither direct nor nested calls may widen it.
        const int other = initial.size() > 1 ? initial.front() : (*token == 0 ? 1 : 0);
        try {
            pin_current_thread(other);
        } catch (const std::invalid_argument&) {
            outside_rejected = rejected(other) && allowed_cpus() == inherited;
        }
        while (!stop.stop_requested()) std::this_thread::yield();
        stop_seen = true;
    }, cpu);
    worker.request_stop();
    worker.join();
    check(running_on == cpu && inherited == std::vector{cpu}, "callback ran on wrong CPU");
    check(stop_seen && outside_rejected, "lost stop request or widened CPU mask");
    check(rejected(-1) && rejected(std::numeric_limits<int>::max()), "accepted invalid CPU");
    check(initial == allowed_cpus(), "changed creator affinity");
    std::cout << "PASS inherited " << initial.size() << " CPUs, pinned and verified CPU " << cpu << '\n';
}
