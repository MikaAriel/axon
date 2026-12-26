#include "../src/cuda_engine.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace axon;
using namespace axon::detail;
using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
constexpr size_t samples = 128;
constexpr size_t warmup = 4;
constexpr auto deadline = std::chrono::milliseconds(1);

struct Job {
    CudaEngine& engine;
    bool bulk;
    size_t count;
    float expected;
    std::unique_ptr<CudaKernel> plan;
    std::shared_ptr<void> a, b, out, in_host, out_host, work;

    Job(CudaEngine& e, bool background)
        : engine(e), bulk(background), count(bulk ? 128 * 128 : 256), expected(bulk ? 128 : 256) {
        auto op = numeric_options(AXON_NUMERIC_MATMUL, 32, bulk ? 128 : 1);
        op.m = op.k = bulk ? 128 : 256;
        const auto fixed = op.m * op.k;
        plan = e.prepare(op, bulk);
        work = e.allocate(plan->workspace_bytes(), false);
        auto host = e.allocate(fixed * sizeof(float), true);
        a = e.allocate(fixed * sizeof(float), false);
        b = e.allocate(count * sizeof(float), false);
        out = e.allocate(count * sizeof(float), false);
        in_host = e.allocate(count * sizeof(float), true);
        out_host = e.allocate(count * sizeof(float), true);
        std::fill_n(static_cast<float*>(host.get()), fixed, 1.0f);
        std::fill_n(static_cast<float*>(in_host.get()), count, 1.0f);
        e.copy(a.get(), host.get(), fixed * sizeof(float), Transfer::h2d, bulk);
        e.synchronize(bulk);
    }

    void run() {
        engine.copy(b.get(), in_host.get(), count * sizeof(float), Transfer::h2d, bulk);
        plan->execute(a.get(), b.get(), out.get(), work.get());
        engine.copy(out_host.get(), out.get(), count * sizeof(float), Transfer::d2h, bulk);
        engine.synchronize(bulk);
    }
    void verify() const {
        auto* first = static_cast<const float*>(out_host.get());
        if (!std::all_of(first, first + count, [&](float v) { return v == expected; }))
            throw std::runtime_error("unexpected CUDA result");
    }
};

struct Times {
    std::array<int64_t, samples> values{};
    Clock::time_point first{}, last{};
    std::exception_ptr error;

    void measure(Job& job, std::barrier<>* gate = nullptr) noexcept {
        try {
            for (size_t i = 0; i < warmup + samples; ++i) {
                if (gate) gate->arrive_and_wait();
                const auto begin = Clock::now();
                job.run();
                last = Clock::now();
                if (i == warmup) first = begin;
                if (i >= warmup) values[i - warmup] = std::chrono::duration_cast<Ns>(last - begin).count();
            }
            job.verify();
        } catch (...) {
            error = std::current_exception();
            if (gate) gate->arrive_and_drop();
        }
    }
    void report(bool active, int64_t elapsed_ns) const {
        if (!active) {
            std::cout << "null";
            return;
        }
        auto order = values;
        std::sort(order.begin(), order.end());
        auto over = std::count_if(order.begin(), order.end(), [](int64_t n) { return Ns(n) > deadline; });
        std::cout << "{\"p50_ns\":" << order[(samples - 1) / 2]
                  << ",\"p999_ns\":" << order[(samples * 999 - 1) / 1000]
                  << ",\"max_ns\":" << order.back() << ",\"over_1ms\":" << over
                  << ",\"jobs_per_sec\":" << samples * 1e9 / elapsed_ns << ",\"samples_ns\":[";
        for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
        std::cout << "]}";
    }
};

void trial(Job& latency, Job& bulk, bool low, bool background) {
    Times a, b;
    if (low && background) {
        std::barrier gate(2);
        std::jthread worker([&] { b.measure(bulk, &gate); });
        a.measure(latency, &gate);
    } else if (low) a.measure(latency);
    else b.measure(bulk);
    if (a.error) std::rethrow_exception(a.error);
    if (b.error) std::rethrow_exception(b.error);
    const auto begin = !low ? b.first : !background ? a.first : std::min(a.first, b.first);
    const auto end = !low ? b.last : !background ? a.last : std::max(a.last, b.last);
    const auto elapsed = std::chrono::duration_cast<Ns>(end - begin).count();
    std::cout << "{\"mode\":\"" << (low && background ? "paired" : low ? "latency" : "bulk")
              << "\",\"engine_cumulative\":" << latency.engine.diagnostics()
              << ",\"precision\":32,\"latency_gemv_n\":256,\"bulk_gemm_n\":128,\"warmup\":" << warmup
              << ",\"samples\":" << samples << ",\"elapsed_ns\":" << elapsed << ",\"latency\":";
    a.report(low, elapsed);
    std::cout << ",\"bulk\":";
    b.report(background, elapsed);
    std::cout << "}" << std::endl;
}
} // namespace

int main() {
    try {
        for (auto sms : {0u, 8u, 16u}) {
            for (auto bytes : {0u, 16u * 1024}) {
                auto e = make_cuda_engine({0, sms, bytes});
                Job latency(*e, false), bulk(*e, true);
                trial(latency, bulk, true, false);
                trial(latency, bulk, false, true);
                trial(latency, bulk, true, true);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
