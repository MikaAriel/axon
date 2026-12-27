#include <axon/runtime.hpp>
#include <axon/task/thread.hpp>
#ifdef TEST_LOCAL
#include <axon/net/local.hpp>
#endif

#include <algorithm>
#include <array>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <system_error>

namespace {
using namespace axon;

void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("resource test line " + std::to_string(where.line()));
}
template<class F>
void rejected(F test, std::source_location at = std::source_location::current()) {
    try { test(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid_argument at " + std::to_string(at.line()));
}

void pools() {
    using namespace memory;
    Pool growing{{64, 0, 1}};
    rejected([&] { growing.lock_pages(); });
    auto budget = std::make_shared<MemoryBudget>(1 << 20);
    bulk::Frame retained;
    {
        Pool pool({{64, 2, 2}, {128, 1, 1}}, budget);
        const auto used = budget->stats().reserved_bytes;
        {
            auto live = pool.try_acquire(64).value();
            bool blocked = false;
            try { pool.lock_pages(); } catch (const std::logic_error&) { blocked = true; }
            check(blocked);
        }
        try {
            pool.lock_pages();
            pool.lock_pages();
            check(budget->stats().peak_bytes >= used + 256);
        } catch (const std::system_error& e) {
            // Restricted hosts can deny mlock. The original pool must be intact.
            check(e.code().value() == EPERM || e.code().value() == ENOMEM || e.code().value() == EAGAIN);
            std::cout << "mlock denied: " << e.what() << '\n';
        }
        check(budget->stats().reserved_bytes == used);
        retained = pool.try_frame(128, [](auto dst) { dst.back() = std::byte{17}; }).value();
        check(pool.try_acquire(65).error() == status::busy);
        check(pool.try_acquire(64).has_value());
    }
    check(retained.bytes().back() == std::byte{17} && budget->stats().reserved_bytes != 0);
    retained = {};
    check(budget->stats().reserved_bytes == 0);

    auto small = std::make_shared<MemoryBudget>(7000);
    Pool tight({{4096, 1, 1}}, small);
    auto before = small->stats().reserved_bytes;
    bool refused = false;
    try { tight.lock_pages(); } catch (const std::bad_alloc&) { refused = true; }
    check(refused && before == small->stats().reserved_bytes && tight.try_acquire(4096).has_value());
}

NumericOptions gemv() {
    auto spec = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    spec.m = spec.k = spec.lda = 2;
    spec.ldb = spec.axon_only = 1;
    return spec;
}

void ownership() {
    auto hw = hardware::detect();
    const auto mask = task::allowed_cpus();
    check(!mask.empty() && hw.cpus == mask);
    for (const auto& node : hw.numa_nodes) {
        check(!node.cpus.empty());
        for (int cpu : node.cpus) check(std::ranges::binary_search(mask, cpu));
    }
    auto shared = std::make_shared<RuntimeResources>(std::make_shared<memory::MemoryBudget>(1 << 20));
    RuntimeOptions options;
    options.optimization = Optimization::manual;
    options.cpus = {mask.front()};
    options.resources = shared;
    options.pool_policy = PoolPolicy::required;
    options.memory_budget = 1024;
    if (!hw.numa_nodes.empty()) options.numa_node = hw.numa_nodes.front().id;
    if (options.numa_node) options.cpus = {hw.numa_nodes.front().cpus.front()};
    std::optional<NumericPlan> retained;
    {
        Runtime owner(options);
        const auto& plan = owner.initialize();
        check(plan.execution_cpus == options.cpus && plan.cpu_limit == 1 && plan.numa_node == options.numa_node);
        check(owner.managed_budget() == shared->budget());
        check(task::allowed_cpus() == mask);
        retained.emplace(owner.prepare_numeric(gemv()));
        rejected([&] { Runtime(options).initialize(); });
        if (hw.worker_limit() > 1) {
            RuntimeOptions other = options;
            other.numa_node.reset();
            other.cpus = {mask.front() == options.cpus.front() ? mask.back() : mask.front()};
            Runtime second(other);
            check(second.initialize().execution_cpus == other.cpus);
        }
    }
    rejected([&] { Runtime(options).initialize(); });
    retained.reset();
    check(shared->budget()->stats().reserved_bytes == 0);
    Runtime(options).initialize();
    auto bad = options;
    bad.cpus.push_back(options.cpus.front());
    rejected([&] { Runtime(bad).initialize(); });
    bad.cpus = {-1};
    rejected([&] { Runtime(bad).initialize(); });
    bad = options;
    bad.numa_node = -1;
    rejected([&] { Runtime(bad).initialize(); });
    bad = options;
    bad.memory_budget = 1;
    rejected([&] { Runtime(bad).initialize(); });
    Runtime(options).initialize(); // failed startup did not leak a claim
    check(task::allowed_cpus() == mask);
}

void batches() {
    using tuner::accept_parallel;
    benchmark::Samples faster{100,100,90,109,16,20};
    check(accept_parallel(faster, Profile::throughput));
    check(!accept_parallel(faster, Profile::embedded));
    check(!accept_parallel({100,100,90,111,16,20}, Profile::throughput));
    check(accept_parallel({100,120,101,110,16,20}, Profile::latency));
    const auto mask = task::allowed_cpus();
    RuntimeOptions options;
    options.optimization = Optimization::manual;
    options.profile = Profile::throughput;
    options.max_threads = 8;
#ifdef TEST_TBB
    options.backend = Parallel::tbb;
#endif
    options.cpus.assign(mask.begin(), mask.begin() + std::min<std::size_t>(8, mask.size()));
    Runtime runtime(options);
    const auto& plan = runtime.initialize();
    check(plan.cpu_limit <= 8 && plan.cpu_limit <= plan.hardware.worker_limit());
    const auto numeric = runtime.prepare_numeric(gemv());
    const float a[]{1, 2, 3, 4}, b[]{2, 3};
    std::array<NumericJob, 8> jobs{};
    float out[8][2]{};
    for (unsigned i = 0; i < 8; ++i) jobs[i] = {a, 4, b, 2, out[i], 2};
    jobs[7].output = out[0];
    check(runtime.run_numeric_batch(numeric, jobs).status == AXON_ALIAS && !out[0][0]);
    jobs[7].output = out[7];
    jobs[7].a_count = 3;
    check(runtime.run_numeric_batch(numeric, jobs).status == AXON_BAD_LAYOUT && !out[0][0]);
    jobs[7].a_count = 4;
    jobs[7].b = out[0];
    check(runtime.run_numeric_batch(numeric, jobs).status == AXON_ALIAS && !out[0][0]);
    jobs[7].b = b;
    check(plan.cpu_slots->try_acquire(plan.cpu_limit));
    check(runtime.run_numeric_batch(numeric, jobs).status == AXON_NUMERIC_BUSY && !out[0][0]);
    plan.cpu_slots->release(plan.cpu_limit);
    const auto result = runtime.run_numeric_batch(numeric, jobs);
    check(!result.status && result.threads == plan.thread_limit);
    const auto batch = runtime.prepare_numeric_batch(numeric, jobs.size());
    check(batch.threads() == plan.thread_limit && !batch.samples()[0].pairs);
    const auto prepared = runtime.run_numeric_batch(batch, jobs);
    check(!prepared.status && prepared.threads == plan.thread_limit);
    for (auto& y : out) check(y[0] == 8 && y[1] == 18);
    check(task::allowed_cpus() == mask);
    Runtime second(options);
    second.initialize();
    check(second.run_numeric_batch(numeric, jobs).status == AXON_BAD_LAYOUT);
    std::cout << "numeric jobs=8 partitions=" << result.threads << '\n';
}

#ifdef TEST_LOCAL
void local() {
    RuntimeOptions options;
    options.optimization = Optimization::manual;
    options.workload = Workload::thread;
    options.pool_policy = PoolPolicy::required;
    options.worker_cpu = task::allowed_cpus().front();
    options.memory_budget = options.frame_bytes;
    options.realtime = task::RealtimeOptions{.spsc=true};
    auto resources = std::make_shared<RuntimeResources>(std::make_shared<memory::MemoryBudget>(1 << 20));
    options.resources = resources;
    {
        auto cfg = [&] {
            Runtime owner(options);
            const auto& plan = owner.initialize();
            check(plan.peer_cpu == options.worker_cpu && plan.realtime == options.realtime);
            auto c = owner.thread_config("rt");
            check(c.realtime == options.realtime && c.request_slots && c.queue_slots == 1);
            return c;
        }();
        bulk::LocalPeer peer(std::move(cfg), [](context, bulk::Bytes) { return 42u; });
        rejected([&] { Runtime(options).initialize(); });
        auto frame = peer.prepare(1, [](auto) {});
        auto pending = peer.ask(context::for_timeout(std::chrono::seconds(1)), std::move(frame)).value();
        check(pending.get().value().reply == 42);
        check(peer.realtime_stats().pinned_cpu == *options.worker_cpu);
    }
    Runtime(options).initialize();
    options.pool_policy = PoolPolicy::automatic;
    rejected([&] { Runtime bad(options); });
}
#endif
} // namespace

int main() {
    pools();
    ownership();
    batches();
#ifdef TEST_LOCAL
    local();
#endif
}
