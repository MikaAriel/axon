// Opt-in end-to-end benchmark. Includes validation, dispatch and worker joins.
#include <axon/runtime.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include <thread>

namespace {
using namespace axon;
using namespace std::chrono;
using Value = std::int64_t;

void measure(unsigned rows, unsigned cols, unsigned batch, bool idle) {
    const std::size_t count = rows * cols;
    const MathShape shape{rows, cols, cols * 8u, 8, 0, batch};
    RuntimeOptions options{.profile = Profile::embedded, .shapes = {shape}};
    Runtime automatic(options);
    automatic.initialize();
    options.backend = Parallel::serial;
    Runtime serial(options);
    serial.initialize();
    std::vector<Value> input(count * batch), output(input.size()), expected(input.size());
    std::minstd_rand rng(2123);
    std::vector<MathJob> jobs;
    for (std::size_t b = 0; b < batch; ++b) {
        const auto base = b * count;
        for (std::size_t k = 0; k < count; ++k) {
            const auto index = base + k;
            const Value x = rng() % 100 < 85 ? rng() : 0;
            input[index] = x;
            expected[index] = x > 0 ? x : (k >= cols ? expected[index - cols] : 0);
        }
        jobs.push_back({{sizeof(math::I64View), 1, input.data() + base, count * 8,
                         rows, cols, cols * 8u, 8}, nullptr, 0, output.data() + base, count});
    }
    for (int trial = -2; trial < 40; ++trial) {
        for (int pos = 0; pos < 2; ++pos) {
            const bool use_auto = (trial + pos) % 2 == 0;
            auto& rt = use_auto ? automatic : serial;
            std::ranges::fill(output, -1);
            if (idle) std::this_thread::sleep_for(5ms);
            const auto cpu = std::clock();
            const auto start = steady_clock::now();
            const auto actual = rt.run_batch(jobs);
            const auto ns = duration_cast<nanoseconds>(steady_clock::now() - start);
            const auto cpu_us = (std::clock() - cpu) * 1e6 / CLOCKS_PER_SEC;
            if (actual.status != AXON_OK || output != expected ||
                (idle && actual.threads != 1)) throw std::runtime_error("incorrect batch result");
            if (trial < 0) continue;
            rusage usage{};
            getrusage(RUSAGE_SELF, &usage);
            const auto plan = rt.selection(shape);
            std::cout << rows << ',' << cols << ',' << batch << ',' << idle << ',' << trial << ','
                      << (use_auto ? "auto" : "serial") << ',' << math::path(plan.kernel, 8)
                      << ',' << plan.threads << ',' << actual.threads << ',' << ns.count()
                      << ',' << cpu_us << ',' << usage.ru_maxrss << '\n';
        }
    }
}

void numeric(Runtime& rt, unsigned m, unsigned k, unsigned count, microseconds idle) {
    auto spec = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    spec.m = m;
    spec.k = k;
    spec.axon_only = 1;
    const auto op = rt.prepare_numeric(spec);
    const auto prepared = rt.prepare_numeric_batch(op, count, idle);
    std::vector<NumericJob> jobs(count);
    std::vector<float> inputs(count * (m + 1) * k), outputs(count * m), expected(outputs.size());
    std::minstd_rand rng(4242);
    std::ranges::generate(inputs, [&] { return float(int(rng() % 13) - 6); });
    for (unsigned j = 0; j < count; ++j) {
        const auto* a = inputs.data() + j * (m + 1) * k;
        const auto* b = a + m * k;
        jobs[j] = {a, m*k, b, k, outputs.data() + j*m, m};
        for (unsigned row = 0; row < m; ++row)
            for (unsigned col = 0; col < k; ++col)
                expected[j*m + row] += a[row*k + col] * b[col];
    }
    for (int trial = -2; trial < 40; ++trial) {
        for (int pos = 0; pos < 2; ++pos) {
            const bool tuned = (pos + trial) % 2 == 0;
            std::ranges::fill(outputs, -1000000.f);
            if (idle.count()) std::this_thread::sleep_for(idle);
            const auto start = steady_clock::now();
            const auto r = tuned ? rt.run_numeric_batch(prepared, jobs) : rt.run_numeric_batch(op, jobs);
            const auto ns = duration_cast<nanoseconds>(steady_clock::now() - start);
            if (r.status != AXON_OK || outputs != expected) throw std::runtime_error("incorrect GEMV batch");
            if (trial >= 0)
                std::cout << m << ',' << k << ',' << count << ',' << idle.count() << ',' << trial << ','
                          << (tuned ? "prepared" : "default") << ',' << r.threads << ',' << ns.count() << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--numeric") {
        Runtime rt({.profile = Profile::throughput, .max_threads = 4});
        rt.initialize();
        std::cout << "rows,cols,batch,idle_us,trial,mode,partitions,ns\n";
        for (auto gap : {0ms, 5ms}) {
            numeric(rt, 2, 2, 8, gap);
            numeric(rt, 64, 256, 8, gap);
            numeric(rt, 256, 256, 8, gap);
        }
        return 0;
    }
    if (argc != 1) return 2;
    std::cout << "rows,cols,batch,idle,trial,backend,kernel,planned,partitions,ns,cpu_us,process_peak_kib\n";
    for (bool idle : {false, true}) {
        measure(8, 256, 8, idle);
        measure(64, 512, 4, idle);
    }
}
