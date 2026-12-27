#include <axon/axon.hpp>

#include <array>
#include <chrono>
#include <stdexcept>
#include <thread>

namespace {
using namespace axon;
void require(bool condition) {
    if (!condition) throw std::runtime_error("runtime policy contract violated");
}
void invalid(auto&& run) {
    try { run(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid runtime policy accepted");
}
} // namespace

int main() {
    using namespace std::chrono_literals;
    hardware::Profile h;
    h.physical_memory = 64u << 20;
    h.memory_limit = 16u << 20;
    RuntimePolicy policy;
    auto o = policy.options(h);
    require(o.managed_budget->stats().limit_bytes == *h.memory_limit &&
            o.profile == Profile::balanced && !o.realtime);
    require(policy.request_context().deadline == axon::clock::time_point::max());
    policy.memory_limit = 1u << 20;
    policy.policy = ExecutionPolicy::latency;
    o = policy.options(h);
    require(o.managed_budget->stats().limit_bytes == *policy.memory_limit &&
            o.calibration_budget_bytes == *policy.memory_limit && o.profile == Profile::latency);
    policy.policy = ExecutionPolicy::throughput;
    h.memory_limit = 0;
    o = policy.options(h);
    require(o.profile == Profile::throughput && !o.numeric_only &&
            !o.managed_budget->stats().limit_bytes && !o.calibration_budget_bytes);
    h.memory_limit.reset();
    policy.memory_limit.reset();
    require(policy.options(h).managed_budget->stats().limit_bytes == h.physical_memory);
    policy.policy = static_cast<ExecutionPolicy>(17);
    invalid([&] { (void)policy.options(h); });
    RuntimePolicy realtime{.policy = ExecutionPolicy::realtime,
                           .memory_limit = 1u << 20, .deadline_us = 1000};
    std::stop_source stop;
    const auto start = axon::clock::now();
    const auto request = realtime.request_context(stop.get_token());
    require(request.deadline >= start + 1ms && request.deadline <= axon::clock::now() + 1ms);
    stop.request_stop();
    require(request.stop.stop_requested());
    auto bad = realtime;
    bad.deadline_us = UINT64_MAX;
    invalid([&] { (void)bad.request_context(); });
    invalid([&] { (void)bad.options(h); });
    bad = realtime;
    bad.memory_limit = 1;
    invalid([&] { (void)bad.options(h); });
    auto options = realtime.options(h);
    require(options.realtime && options.optimization == Optimization::manual &&
            options.pool_policy == PoolPolicy::required && options.thread_endpoint == ThreadEndpoint::local &&
            options.workload == Workload::thread && options.profile == Profile::latency &&
            !options.calibration_budget_bytes);
    auto op = numeric_options(AXON_NUMERIC_MATMUL, 32, 8);
    op.m = op.k = 8;
    op.provider = AXON_NUMERIC_AXON;
    device::Request input{op};
    input.managed_budget = std::make_shared<memory::MemoryBudget>(2u << 20);
    invalid([&] { (void)realtime.recommend(h, input); });
    input.managed_budget = std::make_shared<memory::MemoryBudget>(1u << 20);
    const auto ordinary = RuntimePolicy{}.recommend(h, input);
    require(ordinary.options.managed_budget == input.managed_budget &&
            ordinary.options.profile == Profile::embedded && ordinary.frame_payload_bytes == 256);
#ifdef AXON_HAS_LOCAL
    Runtime runtime(options);
    require(runtime.initialize().realtime.has_value());
    require(runtime.thread_config("rt").managed_budget == options.managed_budget);
    const auto recommendation = realtime.recommend(h, input);
    require(recommendation.options.realtime && recommendation.options.managed_budget == input.managed_budget);
    {
        Runtime rt(recommendation.options);
        const auto& plan = rt.initialize();
        std::array<float, 64> a{}, b{}, c{};
        a[0] = 2;
        b[0] = 3;
        const auto before = rt.budget_stats().value();
        require(plan.numeric.front().try_execute(a.data(), a.size(), b.data(), b.size(), c.data(),
                                                 c.size()) == AXON_OK);
        const auto after = rt.budget_stats().value();
        require(c[0] == 6 && before.reserved_bytes == after.reserved_bytes &&
                after.limit_bytes == *realtime.memory_limit && !after.failures);
        const auto cfg = rt.thread_config("rt-operation");
        require(cfg.realtime && cfg.request_slots && !cfg.frame_pool.empty() && cfg.managed_budget);
        bulk::LocalPeer worker(cfg, [](context, bulk::Bytes bytes) { return bytes.size(); });
        require(worker.realtime_stats().enabled);
        auto frame = worker.prepare(sizeof(c), [](auto) {});
        const auto expired = realtime.request_context();
        std::this_thread::sleep_until(expired.deadline);
        auto rejected = worker.ask(expired, std::move(frame));
        require(!rejected && rejected.error().reason == status::expired);
        auto slow = realtime;
        slow.deadline_us = 2'000'000;
        auto reply = worker.ask(slow.request_context(), std::move(frame)).value().get();
        require(reply && reply->reply == sizeof(c));
    }
    require(input.managed_budget->stats().reserved_bytes == 0);
#else
    invalid([&] { (void)realtime.recommend(h, input); });
#endif
}
