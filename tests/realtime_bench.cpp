// Standalone Linux worker comparison. The input CPU mask selects producer
// and worker CPUs. A single allowed CPU exercises shared-core scheduling.
#include <axon/memory/budget.hpp>
#include <axon/net/local.hpp>
#include <axon/task/thread.hpp>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace axon;
using namespace axon::bulk;
using namespace std::chrono_literals;
constexpr std::size_t count = 5000;
constexpr auto deadline = 10ms;

rusage usage() {
    rusage sample{};
    if (getrusage(RUSAGE_SELF, &sample)) throw std::runtime_error("getrusage failed");
    return sample;
}

void measure(unsigned round, bool spsc) {
    const auto cpus = task::allowed_cpus();
    const int producer_cpu = cpus.front();
    const int worker_cpu = cpus.size() > 1 ? cpus[1] : cpus.front();
    Config cfg;
    cfg.target = "worker";
    cfg.peer_cpu = worker_cpu;
    cfg.max_bytes = cfg.inline_bytes = 1024;
    cfg.frame_pool = {{1024, 2, 2}};
    cfg.request_slots = 3;
    cfg.queue_slots = 2;
    cfg.managed_budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    cfg.realtime = task::RealtimeOptions{.stack_prefault_bytes = 16384, .spsc = spsc};
    LocalPeer peer(cfg, [](context, Bytes b) { return b.size(); });
    // Narrow only after the worker has inherited its permitted CPU set.
    task::pin_current_thread(producer_cpu);
    const Producer fill = [](auto b) { b.front() = std::byte{1}; };
    std::vector<std::int64_t> ns(count);
    std::size_t rejected{}, failed{}, missed{};
    auto sample = [&] {
        const auto start = axon::clock::now();
        auto pending = peer.ask({start + deadline}, peer.prepare(1024, fill));
        if (!pending) ++rejected;
        else {
            const auto result = pending->get();
            if (!result) ++failed;
            else if (result->reply != 1024) throw std::runtime_error("incorrect response");
        }
        const auto stop = axon::clock::now();
        if (stop >= start + deadline) ++missed;
        return std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
    };
    for (int i = 0; i < 100; ++i) sample();
    rejected = failed = missed = 0;
    const auto baseline = peer.realtime_stats();
    const auto before = usage();
    const auto begin = axon::clock::now();
    for (auto& elapsed : ns) elapsed = sample();
    const auto time = std::chrono::duration<double>(axon::clock::now() - begin).count();
    const auto after = usage();
    const auto stats = peer.realtime_stats();
    if (stats.submitted - baseline.submitted + rejected != count ||
        stats.completed - baseline.completed + rejected != count)
        throw std::runtime_error("missing completion");
    std::sort(ns.begin(), ns.end());
    std::cout << R"({"round":)" << round << R"(,"inbox":")" << (spsc ? "spsc" : "channel")
              << R"(","scheduler":"normal","rt_kernel":)" << (task::realtime_kernel() ? "true" : "false")
              << R"(,"producer_cpu":)" << producer_cpu << R"(,"worker_cpu":)" << worker_cpu
              << R"(,"attempts":)" << count << R"(,"deadline_ms":)" << deadline.count()
              << R"(,"rejected":)" << rejected << R"(,"failed":)" << failed
              << R"(,"expired":)" << stats.expired - baseline.expired
              << R"(,"wall_deadline_misses":)" << missed
              << R"(,"success_per_s":)" << (count - rejected - failed) / time
              << R"(,"p50_ns":)" << ns[count / 2 - 1] << R"(,"p99_ns":)" << ns[count * 99 / 100 - 1]
              << R"(,"p999_ns":)" << ns[count * 999 / 1000 - 1] << R"(,"max_ns":)" << ns.back()
              << R"(,"minor_faults":)" << after.ru_minflt - before.ru_minflt
              << R"(,"major_faults":)" << after.ru_majflt - before.ru_majflt
              << R"(,"managed_bytes":)" << cfg.managed_budget->stats().reserved_bytes << "}\n";
}
} // namespace

int main() {
    for (unsigned round = 0; round < 4; ++round) {
        for (unsigned first = 0; first < 2; ++first) {
            std::exception_ptr error;
            std::jthread producer([&] {
                try { measure(round + 1, (round + first) % 2); }
                catch (...) { error = std::current_exception(); }
            });
            producer.join();
            if (error) std::rethrow_exception(error);
        }
    }
}
