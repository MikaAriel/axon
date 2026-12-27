// Opt-in end-to-end benchmark. Includes validation, dispatch and worker joins.
#include <axon/runtime.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <ctime>
#include <iostream>
#include <numeric>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include <thread>

namespace {
using namespace axon;
using namespace std::chrono;
using Value = std::int64_t;

// One seed identifies the size order, task permutations, and round schedule.
// Prepare the same logical job once and time only validation plus execution.
void order_sweep(unsigned seed, unsigned rounds) {
    Runtime rt({.optimization = Optimization::manual, .numeric_only = true});
    rt.initialize();
    auto shape = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    shape.m = 2;
    shape.k = 3;
    shape.axon_only = 1;
    const auto op = rt.prepare_numeric(shape);
    std::mt19937 random(seed);
    std::array counts{128u, 256u, 512u, 1024u, 2048u, 4095u, 4096u, 4097u, 8192u};
    std::shuffle(counts.begin(), counts.end(), random);
    std::cout << "jobs,round,position,order,cpu,ns,verified\n";
    for (const auto n : counts) {
        const auto plan = rt.prepare_numeric_batch(op, n);
        std::vector<float> a(6*n), out(3*n);
        std::iota(a.begin(), a.end(), 1.f);
        const float b[]{1, 2, -1};
        constexpr std::array labels{"ordered", "swap_first", "reverse", "shuffled", "gapped"};
        std::array<std::vector<NumericJob>, labels.size()> sets;
        for (unsigned i = 0; i < n; ++i)
            sets[0].push_back({a.data()+6*i, 6, b, 3, out.data()+2*i, 2});
        for (auto index : {1, 2, 3}) sets[index] = sets[0];
        std::swap(sets[1][0], sets[1][1]);
        std::reverse(sets[2].begin(), sets[2].end());
        std::shuffle(sets[3].begin(), sets[3].end(), random);
        sets[4] = sets[3];
        for (auto& job : sets[4])
            job.output = out.data() + 3*((static_cast<const float*>(job.a) - a.data()) / 6);
        std::array order{0, 1, 2, 3, 4};
        for (int round = -2; round < static_cast<int>(rounds); ++round) {
            std::shuffle(order.begin(), order.end(), random);
            int pos = 0;
            for (auto variant : order) {
                std::fill(out.begin(), out.end(), -1.f);
                const int cpu = sched_getcpu();
                const auto start = steady_clock::now();
                const auto result = rt.run_numeric_batch(plan, sets[variant]);
                const auto elapsed = duration_cast<nanoseconds>(steady_clock::now() - start).count();
                if (cpu < 0 || cpu != sched_getcpu() || result.status || result.threads != 1)
                    throw std::runtime_error("order sweep failed or CPU changed; pin with taskset");
                const auto stride = variant == 4 ? 3u : 2u;
                for (unsigned i = 0; i < n; ++i) {
                    if (out[stride*i] != float(12*i+2) || out[stride*i+1] != float(12*i+8) ||
                        (stride == 3 && out[3*i+2] != -1.f))
                        throw std::runtime_error("incorrect order sweep result");
                }
                if (round >= 0)
                    std::cout << n << ',' << round << ',' << pos++ << ',' << labels[variant]
                              << ',' << cpu << ',' << elapsed << ",1\n";
            }
        }
    }
}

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
    if (argc >= 2 && std::string_view(argv[1]) == "--order") {
        unsigned seed = 924, rounds = 9;
        auto parse = [](std::string_view text, unsigned& value) {
            auto end = text.data() + text.size();
            auto [p, e] = std::from_chars(text.data(), end, value);
            return p == end && e == std::errc{};
        };
        if (argc > 4 || (argc >= 3 && !parse(argv[2], seed)) ||
            (argc >= 4 && !parse(argv[3], rounds)) || !rounds || rounds > 10000) return 2;
        order_sweep(seed, rounds);
        return 0;
    }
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
