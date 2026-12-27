#include "../src/cuda_engine.hpp"

#include <algorithm>
#include <barrier>
#include <charconv>
#include <chrono>
#include <ctime>
#include <exception>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace axon;
using namespace axon::detail;
using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
constexpr auto deadline = std::chrono::milliseconds(1);

struct Options {
    CudaConfig config;
    std::vector<unsigned> sms{0, 8, 16};
    std::vector<size_t> chunks{0, 16384};
    std::vector<std::string_view> modes{"latency", "bulk", "paired"};
    std::optional<unsigned> seed;
    size_t samples = 128, warmup = 4;
};

constexpr auto usage =
    "axon_cuda_mixed_bench [--sms N] [--chunk-bytes 0|16384|32768|65536|all] "
    "[--chunks-per-wait 1..64] [--latency-polls -1..256] [--bulk-polls -1..256] "
    "[--mode latency|bulk|paired|independent|all] [--samples N] [--warmup N] [--seed N]";

template<class T> T number(std::string_view arg) {
    T result{};
    const auto end = arg.data() + arg.size();
    const auto [ptr, error] = std::from_chars(arg.data(), end, result);
    if (error != std::errc{} || ptr != end) throw std::invalid_argument(usage);
    return result;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::invalid_argument(usage);
        const std::string_view key = argv[i], value = argv[i+1];
        if (key == "--sms") o.sms = {number<unsigned>(value)};
        else if (key == "--chunk-bytes") {
            if (value == "all") o.chunks = {0, 16384, 32768, 65536};
            else {
                const auto bytes = number<size_t>(value);
                if (bytes && bytes != 16384 && bytes != 32768 && bytes != 65536)
                    throw std::invalid_argument(usage);
                o.chunks = {bytes};
            }
        } else if (key == "--chunks-per-wait") o.config.chunks_per_wait = number<unsigned>(value);
        else if (key == "--latency-polls") o.config.latency_polls = number<int>(value);
        else if (key == "--bulk-polls") o.config.bulk_polls = number<int>(value);
        else if (key == "--samples") o.samples = number<size_t>(value);
        else if (key == "--warmup") o.warmup = number<size_t>(value);
        else if (key == "--seed") o.seed = number<unsigned>(value);
        else if (key == "--mode") {
            if (value == "all") o.modes = {"latency", "bulk", "paired"};
            else if (value == "latency" || value == "bulk" || value == "paired" || value == "independent")
                o.modes = {value};
            else throw std::invalid_argument(usage);
        } else throw std::invalid_argument(usage);
    }
    if (!o.samples || o.samples > 1000000 || o.warmup > 1000000 ||
        !o.config.chunks_per_wait || o.config.chunks_per_wait > 64 ||
        (o.chunks.size() == 1 && !o.chunks.front() && o.config.chunks_per_wait != 1))
        throw std::invalid_argument(usage);
    return o;
}

int64_t cpu_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) throw std::runtime_error("thread CPU clock unavailable");
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

struct Job {
    CudaEngine& engine;
    bool bulk;
    size_t count;
    unsigned sequence{};
    std::unique_ptr<CudaKernel> plan;
    std::shared_ptr<void> a, b, out, in_host, out_host, work;

    Job(CudaEngine& e, bool background)
        : engine(e), bulk(background), count(bulk ? 128 * 128 : 256) {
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

    void update() {
        // Changing B's first row changes every output element. All sums
        // remain exact FP32 integers even at the largest accepted run size.
        std::fill_n(static_cast<float*>(in_host.get()), bulk ? 128 : 1, float(++sequence + 1));
    }
    void run() {
        engine.copy(b.get(), in_host.get(), count * sizeof(float), Transfer::h2d, bulk);
        plan->execute(a.get(), b.get(), out.get(), work.get());
        engine.copy(out_host.get(), out.get(), count * sizeof(float), Transfer::d2h, bulk);
        engine.synchronize(bulk);
    }
    void verify() const {
        auto* first = static_cast<const float*>(out_host.get());
        const auto expected = float((bulk ? 128 : 256) + sequence);
        if (!std::all_of(first, first + count, [&](float v) { return v == expected; }))
            throw std::runtime_error("unexpected CUDA result");
    }
};

struct Times {
    std::vector<int64_t> values;
    std::vector<Clock::time_point> starts;
    int64_t thread_cpu_ns{};
    Clock::time_point first{}, last{};
    std::exception_ptr error;

    explicit Times(size_t samples) : values(samples), starts(samples) {}

    void measure(Job& job, size_t warmup, std::barrier<>* gate = nullptr, bool independent = false) noexcept {
        try {
            int64_t cpu_start{};
            for (size_t i = 0; i < warmup + values.size(); ++i) {
                if (gate && (!independent || i == warmup)) gate->arrive_and_wait();
                if (i == warmup) {
                    cpu_start = cpu_ns();
                    first = Clock::now();
                }
                job.update();
                const auto begin = Clock::now();
                job.run();
                const auto end = Clock::now();
                job.verify();
                if (i >= warmup) {
                    starts[i - warmup] = begin;
                    values[i - warmup] = std::chrono::duration_cast<Ns>(end - begin).count();
                }
            }
            last = Clock::now();
            thread_cpu_ns = cpu_ns() - cpu_start;
        } catch (...) {
            error = std::current_exception();
            if (gate) gate->arrive_and_drop();
        }
    }
    void report(Clock::time_point origin, int64_t elapsed_ns) const {
        const auto samples = values.size();
        if (!samples) {
            std::cout << "null";
            return;
        }
        auto order = values;
        std::sort(order.begin(), order.end());
        auto over = std::count_if(order.begin(), order.end(), [](int64_t n) { return Ns(n) > deadline; });
        std::cout << "{\"p50_ns\":" << order[(samples - 1) / 2]
                  << ",\"p95_ns\":" << order[(samples * 95 - 1) / 100]
                  << ",\"p99_ns\":" << order[(samples * 99 - 1) / 100]
                  << ",\"p999_ns\":" << order[(samples * 999 - 1) / 1000]
                  << ",\"max_ns\":" << order.back() << ",\"over_1ms\":" << over
                  << ",\"verified_samples\":" << samples << ",\"thread_cpu_ns\":" << thread_cpu_ns
                  << ",\"lane_elapsed_ns\":" << std::chrono::duration_cast<Ns>(last - first).count()
                  << ",\"jobs_per_sec\":" << samples * 1e9 / elapsed_ns << ",\"samples_ns\":[";
        for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
        std::cout << "],\"start_offsets_ns\":[";
        for (size_t i = 0; i < samples; ++i)
            std::cout << (i ? "," : "") << std::chrono::duration_cast<Ns>(starts[i] - origin).count();
        std::cout << "]}";
    }
};

void trial(Job& latency, Job& bulk, std::string_view mode, const Options& o) {
    const bool low = mode != "bulk", background = mode != "latency";
    Times a(low ? o.samples : 0), b(background ? o.samples : 0);
    const auto before = latency.engine.diagnostics();
    if (low && background) {
        std::barrier gate(2);
        const bool independent = mode == "independent";
        std::jthread worker([&] { b.measure(bulk, o.warmup, &gate, independent); });
        a.measure(latency, o.warmup, &gate, independent);
    } else if (low) a.measure(latency, o.warmup);
    else b.measure(bulk, o.warmup);
    if (a.error) std::rethrow_exception(a.error);
    if (b.error) std::rethrow_exception(b.error);
    const auto begin = !low ? b.first : !background ? a.first : std::min(a.first, b.first);
    const auto end = !low ? b.last : !background ? a.last : std::max(a.last, b.last);
    const auto elapsed = std::chrono::duration_cast<Ns>(end - begin).count();
    std::cout << "{\"mode\":\"" << mode << "\",\"seed\":" << (o.seed ? std::to_string(*o.seed) : "null")
              << ",\"engine_before_warmup\":" << before << ",\"engine_cumulative\":" << latency.engine.diagnostics()
              << ",\"precision\":32,\"latency_gemv_n\":256,\"bulk_gemm_n\":128,\"warmup\":" << o.warmup
              << ",\"samples\":" << o.samples << ",\"elapsed_includes_verification\":true"
              << ",\"elapsed_ns\":" << elapsed << ",\"latency\":";
    a.report(begin, elapsed);
    std::cout << ",\"bulk\":";
    b.report(begin, elapsed);
    std::cout << "}" << std::endl;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        const auto o = parse(argc, argv);
        std::vector<CudaConfig> configs;
        for (auto sms : o.sms) {
            for (auto bytes : o.chunks) {
                auto c = o.config;
                c.latency_sms = sms;
                c.chunk_bytes = bytes;
                if (!bytes) c.chunks_per_wait = 1;
                configs.push_back(c);
            }
        }
        std::mt19937 rng(o.seed.value_or(0));
        if (o.seed) std::shuffle(configs.begin(), configs.end(), rng);
        for (auto c : configs) {
            auto e = make_cuda_engine(c);
            Job latency(*e, false), bulk(*e, true);
            auto modes = o.modes;
            if (o.seed) std::shuffle(modes.begin(), modes.end(), rng);
            for (auto mode : modes) trial(latency, bulk, mode, o);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
