#include <axon/runtime.hpp>
#include <axon/task/thread.hpp>
#ifdef AXON_LOCAL_RUNTIME
#include <axon/net/local.hpp>
using TestPeer = axon::bulk::LocalPeer;
#elif !defined(AXON_NO_BULK)
#include <axon/net/peer.hpp>
using TestPeer = axon::bulk::Peer;
#endif

#include <array>
#include <chrono>
#include <future>
#include <source_location>
#include <stdexcept>

namespace {
using namespace axon;
using memory::MemoryBudget;

void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("managed runtime failure at " + std::to_string(where.line()));
}
void frames() {
    auto budget = std::make_shared<MemoryBudget>(1 << 16);
    RuntimeOptions options{.memory_budget=1024, .pool_policy=PoolPolicy::required,
                           .calibration_budget_bytes=0, .managed_budget=budget};
    auto block = budget->reserve(1 << 16);
    std::optional<bulk::Frame> survivor;
    {
        Runtime rt(options);
        try { rt.initialize(); check(false); } catch (const std::bad_alloc&) {}
        check(rt.budget_stats()->reserved_bytes == (1 << 16));
        block.reset();
        check(rt.initialize().reserved_payload_bytes == 1024);
        survivor = rt.try_frame(1024, [](auto bytes) { bytes.front() = std::byte{42}; }).value();
        check(rt.try_frame(1024, [](auto) {}).error() == status::busy);
    }
    check(budget->stats().reserved_bytes >= 1024 && survivor->bytes()[0] == std::byte{42});
    std::jthread([held = std::move(*survivor)] {}).join();
    check(budget->stats().reserved_bytes == 0);

    Runtime manual({.optimization=Optimization::manual, .managed_budget=budget});
    manual.initialize();
    block = budget->reserve((1 << 16) - 64);
    bool entered = false;
    check(manual.try_frame(65, [&](auto) { entered = true; }).error() == status::busy);
    check(!entered && budget->stats().last_shortfall_bytes == 1);
    block.reset();
    check(manual.try_frame(64, [](auto) {}).has_value());
}

void planning() {
    auto budget = std::make_shared<MemoryBudget>(1 << 20);
    std::optional<NumericPlan> survivor;
    auto fft = numeric_options(AXON_NUMERIC_FFT, 32, 256);
    fft.inplace = 1;
    {
        Runtime rt({.managed_budget=budget, .cache_only=true, .tune_kernels=true});
        check(rt.initialize().calibration_incomplete);
        survivor = rt.prepare_numeric(fft);
        check(survivor->diagnostics().contains("\"calibration_required_bytes\":5120"));
        check(survivor->diagnostics().contains("\"calibration_peak_bytes\":0"));
        check(rt.budget_stats()->reserved_bytes > 256 * sizeof(float));
    }
    std::array<float,512> buffer{1};
    check(survivor->execute(buffer.data(),512,nullptr,0,buffer.data(),512) == AXON_OK);
    check(buffer[510] == 1);
    survivor.reset();
    check(!budget->stats().reserved_bytes);
    Runtime rt({.managed_budget=budget, .prepare_budget_us=1, .tune_kernels=true});
    check(rt.initialize().calibration_incomplete);
    check(rt.plan().math_samples.pairs == 0);
    auto mm = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    mm.m = mm.k = 1024;
    check(rt.prepare_numeric(mm).diagnostics().contains("\"shortfall_bytes\":12288"));
    Runtime low({.managed_budget=std::make_shared<MemoryBudget>(0)});
    check(low.initialize().calibration_incomplete);
    try { (void)low.prepare_numeric(fft); check(false); } catch (const std::bad_alloc&) {}
    check(!low.budget_stats()->reserved_bytes);
    auto invalid = fft;
    invalid.n = 7;
    Runtime retry({.memory_budget=1024, .pool_policy=PoolPolicy::required,
                   .calibration_budget_bytes=0, .numeric={invalid}, .managed_budget=budget});
    for (int attempt = 0; attempt < 2; ++attempt) {
        try { retry.initialize(); check(false); } catch (const NumericError&) {}
        check(!budget->stats().reserved_bytes);
    }
}

#if !defined(AXON_NO_BULK) || defined(AXON_LOCAL_RUNTIME)
void peers() {
    const auto mask = task::allowed_cpus();
    auto budget = std::make_shared<MemoryBudget>(2 << 20);
    Runtime rt({.memory_budget=1024, .workload=Workload::thread, .tune_affinity=true,
                .pool_policy=PoolPolicy::required, .backend=Parallel::serial,
                .managed_budget=budget, .mixed_fft_points=4096});
    const auto& p = rt.initialize();
    check(task::allowed_cpus() == mask);
    check(p.peer_cpu.has_value() == p.compute_cpu.has_value());
    check(!p.compute_cpu || *p.compute_cpu != *p.peer_cpu);
    if (p.hardware.worker_limit() > 1) check(p.affinity_samples.pairs == 20);
    bulk::Config config;
    config.target = "managed-test";
    config.max_bytes = config.inline_bytes = 1024;
    rt.apply(config);
    rt.apply(config);
    check(config.managed_budget == budget && !budget->stats().reserved_bytes);
    auto receive = [](context, bulk::Bytes bytes) { return bytes.size(); };
    std::optional<bulk::Pending> held;
    {
        TestPeer first(config, receive);
        const auto one = budget->stats().reserved_bytes;
        check(one >= p.reserved_payload_bytes);
        {
            auto token = budget->reserve(budget->stats().limit_bytes - 2 * one + 1);
            try { TestPeer second(config, receive); check(false); } catch (const std::bad_alloc&) {}
        }
        check(budget->stats().reserved_bytes == one);
        TestPeer second(config, receive);
        check(budget->stats().reserved_bytes == 2 * one);
        auto frame = first.prepare(1024, [](auto) {});
        held.emplace(first.ask({axon::clock::now() + std::chrono::seconds(5)}, std::move(frame)).value());
    }
    check(budget->stats().reserved_bytes && held->get()->reply == 1024);
    held.reset();
    check(!budget->stats().reserved_bytes);
}
#endif
}

int main() {
    frames();
    planning();
#if !defined(AXON_NO_BULK) || defined(AXON_LOCAL_RUNTIME)
    peers();
#endif
}
