#include <axon/axon.hpp>
#include "../src/device_rules.hpp"

#include <array>
#include <stdexcept>
#include <string_view>

namespace {
using namespace axon;
void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid device recommendation");
}
void invalid(const auto& operation) {
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("device options accepted");
}
}

int main() {
    hardware::Profile h;
    h.arch = "arm";
    h.machine = "armv6l";
    h.abi = "eabihf";
    h.cpus = {0};
    h.vfp = true;
    h.compatible = {"raspberrypi,model-zero-w", "brcm,bcm2835"};
    device::Request empty;
    invalid([&] { (void)device::recommend(h, empty); });
    auto mm = numeric_options(AXON_NUMERIC_MATMUL, 32, 16);
    mm.m = mm.k = 16;
    mm.provider = AXON_NUMERIC_AXON;
    device::Request request{mm};
    request.max_in_flight = 4;
    auto r = device::recommend(h, request);
    require(r.frame_payload_bytes == 4096 && r.options.memory_budget == 4096);
    require(r.options.numeric[0].provider == AXON_NUMERIC_AXON && r.options.numeric[0].lda == 16);
    request.memory_budget = 0;
    require(device::recommend(h, request).options.memory_budget == 0);
    request.pool_policy = PoolPolicy::required;
    invalid([&] { (void)device::recommend(h, request); });
    request.memory_budget.reset();
    request.retained_frames = 1;
    request.operation.n = 1;
    r = device::recommend(h, request);
    require(r.options.simultaneous == 5 && r.frame_payload_bytes == 320 && r.max_in_flight == 4);
    Runtime runtime(r.options);
    require(runtime.initialize().reserved_payload_bytes == 320);
    request.operation.n = UINT64_MAX;
    invalid([&] { (void)device::recommend(h, request); });
    auto large = mm;
    large.m = large.n = large.k = 128;
    invalid([&] { (void)device::recommend(h, {large, Profile::embedded, Workload::frames,
                                             PoolPolicy::automatic, 17}); });
    request.operation = mm;
    request.retained_frames = UINT32_MAX;
    invalid([&] { (void)device::recommend(h, request); });
    request.retained_frames = 0;
    request.max_in_flight = 0;
    invalid([&] { (void)device::recommend(h, request); });
    request.max_in_flight.reset();
    request.workload = Workload::thread;
#ifdef AXON_HAS_LOCAL
    const auto key = device::hardware_key(h);
    require(!key.empty());
    const device::detail::Rule rule{"test", key, Profile::latency, 32, 16, 4, 8,
                                    device::runtime_build_id(), axon_math_build_id()};
    request.profile = Profile::latency;
    auto resolve = [&] { return device::detail::resolve(h, request, {&rule, 1}); };
    r = resolve();
    require(r.target == "test" && r.max_in_flight == 4 && *r.options.queue_slots == 8);
    require(r.request_payload_bytes == 1280 && r.queue_bytes > 0);
    Runtime worker(r.options);
    require(worker.initialize().reserved_payload_bytes == 4096 + 1280);
    const auto cfg = worker.thread_config("device");
    require(cfg.request_slots == 5 && cfg.queue_slots == 8 && cfg.frame_pool[0].bytes == 1024);
    const std::array duplicates{rule,rule};
    require(device::detail::resolve(h, request, duplicates).reason == "ambiguous");
    h.compatible[0] = "raspberrypi,model-zero-2-w";
    require(resolve().target.empty());
    h.compatible[0] = "raspberrypi,model-zero-w";
    h.cpu_quota = 0.5;
    require(resolve().target.empty());
    h.cpu_quota.reset();
    request.operation.lda = 17;
    require(resolve().target.empty());
    request.operation.lda = 0;
    request.max_in_flight = 1;
    require(resolve().target.empty() && resolve().max_in_flight == 1);
    request.compute_on_worker = true;
    invalid([&] { (void)resolve(); });
    request.managed_budget = std::make_shared<memory::MemoryBudget>(1024);
    invalid([&] { (void)resolve(); });
    request.managed_budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    r = resolve();
    require(r.frame_payload_bytes == 2048 && r.worker_workspace_bytes == 3072);
    {
        Runtime runtime(r.options);
        const auto& prepared = runtime.initialize();
        task::NumericWorker<float> worker(prepared.numeric.front(), runtime.thread_config("numeric"),
            [](context, std::span<const float> data){ return data.size(); });
        require(worker.input_bytes() == 2048 && worker.output_bytes() == 1024);
    }
    require(request.managed_budget->stats().reserved_bytes == 0);
    h.compatible.clear();
    require(resolve().reason == "unknown_device");
#else
    invalid([&] { (void)device::recommend(h, request); });
#endif
}
