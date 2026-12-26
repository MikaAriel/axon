// Single outstanding 64-bit descriptor, normal scheduling, polling with yield.
// Latencies include the callback and the producer observing its completion.
#include <axon/task/isolation.hpp>
#include <axon/task/slot_worker.hpp>

#include <sys/resource.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace axon;
using namespace std::chrono_literals;
constexpr std::size_t count = 5000;
constexpr auto deadline = 10ms;

rusage usage() {
    rusage sample{};
    if (getrusage(RUSAGE_SELF, &sample)) throw std::runtime_error("getrusage failed");
    return sample;
}

void report(const char* name, std::vector<std::uint64_t>& samples) {
    std::ranges::sort(samples);
    std::cout << ",\"" << name << "_ns\":{\"p50\":" << samples[count / 2 - 1]
              << ",\"p99\":" << samples[count * 99 / 100 - 1]
              << ",\"p999\":" << samples[count * 999 / 1000 - 1]
              << ",\"max\":" << samples.back() << '}';
}
} // namespace

int main() {
    const auto cpus = task::allowed_cpus();
    const int worker_cpu = cpus[cpus.size() > 1 ? 1 : 0];
    const auto info = task::inspect_isolation(cpus.front(), worker_cpu);
    task::SlotOptions cfg{.slots = 2, .worker_cpu = worker_cpu,
                          .realtime = {.stack_prefault_bytes = 16384, .spsc = true},
                          .budget = std::make_shared<memory::MemoryBudget>(1 << 20)};
    task::SlotWorker<std::uint64_t, std::uint64_t> worker(cfg,
        [](context, std::uint64_t token, task::SlotTicket) { return token; });
    task::pin_current_thread(cpus.front());
    std::vector<std::uint64_t> wall(count), queue(count), service(count);
    std::size_t expired{}, missed{};
    auto sample = [&](std::size_t i) {
        auto start = axon::clock::now();
        auto ticket = worker.try_submit({start + deadline}, i);
        if (ticket) {
            for (;;) {
                auto c = worker.try_take();
                if (c) {
                    if (c->ticket != *ticket) throw std::runtime_error("invalid completion");
                    if (c->outcome != i) {
                        if (c->outcome || c->outcome.error().reason != status::expired)
                            throw std::runtime_error("incorrect response");
                        ++expired;
                    }
                    queue[i] = c->queue_ns;
                    service[i] = c->service_ns;
                    break;
                }
                if (c.error() != status::busy || axon::clock::now() >= start + 5s)
                    throw std::runtime_error("missing completion");
                std::this_thread::yield();
            }
        } else throw std::runtime_error("unexpected submission rejection");
        const auto end = axon::clock::now();
        if (end >= start + deadline) ++missed;
        wall[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    };
    for (std::size_t i = 0; i < 100; ++i) sample(i);
    expired = missed = 0;
    const auto before = usage();
    for (std::size_t i = 0; i < count; ++i) sample(i);
    const auto after = usage();
    std::cout << "{\"scheduler\":\"normal\",\"rt_kernel\":"
              << (info.hardware.realtime_kernel ? (*info.hardware.realtime_kernel ? "true" : "false") : "null")
              << ",\"producer_cpu\":" << cpus.front() << ",\"worker_cpu\":" << worker_cpu
              << ",\"attempts\":" << count << ",\"descriptor_bytes\":" << sizeof(std::uint64_t)
              << ",\"deadline_ms\":" << deadline.count() << ",\"expired\":" << expired
              << ",\"wall_deadline_misses\":" << missed
              << ",\"minor_faults\":" << after.ru_minflt - before.ru_minflt
              << ",\"major_faults\":" << after.ru_majflt - before.ru_majflt
              << ",\"managed_bytes\":" << worker.reserved_bytes();
    report("wall", wall);
    report("queue", queue);
    report("service", service);
    std::cout << "}\n";
}
