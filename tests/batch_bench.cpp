// Opt-in end-to-end benchmark. Includes validation, dispatch and worker joins.
#include <axon/runtime.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <iostream>
#include <random>
#include <stdexcept>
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
        jobs.push_back({{sizeof(axon_i64_view_v1), 1, input.data() + base, count * 8,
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
} // namespace

int main() {
    std::cout << "rows,cols,batch,idle,trial,backend,kernel,planned,partitions,ns,cpu_us,process_peak_kib\n";
    for (bool idle : {false, true}) {
        measure(8, 256, 8, idle);
        measure(64, 512, 4, idle);
    }
}
