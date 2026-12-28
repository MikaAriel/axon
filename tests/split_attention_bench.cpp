#include <axon/split_attention.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace axon::experimental;
using Clock = std::chrono::steady_clock;
using Tail = AttentionPlacement::Tail;
using Schedule = SplitAttention::Schedule;
constexpr unsigned warmup = 4, width = 64;
constexpr auto usage = "split_attention_bench (--cpu|--gpu) --session N [--samples 1..1000]";

std::uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct Options {
    bool gpu{};
    unsigned session{}, samples = 40;
};

Options options(int argc, char** argv) {
    if (argc < 4 || (std::string_view(argv[1]) != "--cpu" && std::string_view(argv[1]) != "--gpu"))
        throw std::invalid_argument(usage);
    Options o{std::string_view(argv[1]) == "--gpu"};
    bool session = false, samples = false;
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 == argc) throw std::invalid_argument(usage);
        const std::string_view key = argv[i], value = argv[i + 1];
        unsigned n{};
        const auto end = value.data() + value.size();
        const auto [p, ec] = std::from_chars(value.data(), end, n);
        if (ec != std::errc{} || p != end) throw std::invalid_argument(usage);
        if (key == "--session" && !session) {
            o.session = n;
            session = true;
        } else if (key == "--samples" && !samples && n && n <= 1000) {
            o.samples = n;
            samples = true;
        } else {
            throw std::invalid_argument(usage);
        }
    }
    if (!session) throw std::invalid_argument(usage);
    return o;
}

struct Plan {
    AttentionPlacement placement;
    AttentionStorage storage{};
    std::unique_ptr<SplitAttention> instance;
    unsigned order{};
    std::uint64_t prepare_ns{};
    explicit Plan(AttentionPlacement p) : placement(p) {}
};

struct Arm {
    std::string_view name;
    Plan& plan;
    Schedule schedule = Schedule::sequential;
    std::uint64_t first_call_ns{};
};

struct Sample {
    unsigned sample, order;
    const Arm& arm;
    std::uint64_t elapsed_ns;
    AttentionTiming timing;
    double max_abs_error, rms_error;

    void print(const Options& o, unsigned tokens, unsigned seed) const {
        const auto& plan = arm.plan;
        const auto& bytes = plan.storage;
        std::cout << "{\"session\":" << o.session << ",\"seed\":" << seed
                  << ",\"samples\":" << o.samples << ",\"warmup\":" << warmup
                  << ",\"sample\":" << sample << ",\"order\":" << order
                  << ",\"tokens\":" << tokens << ",\"width\":" << width
                  << ",\"host_tokens\":" << plan.placement.host_tokens
                  << ",\"arm\":\"" << arm.name << "\",\"elapsed_ns\":" << elapsed_ns
                  << ",\"prepare_order\":" << plan.order << ",\"prepare_ns\":" << plan.prepare_ns
                  << ",\"first_call_ns\":" << arm.first_call_ns
                  << ",\"submit_ns\":" << timing.submit_ns << ",\"cpu_ns\":" << timing.cpu_ns
                  << ",\"gpu_ns\":" << timing.gpu_ns << ",\"wait_ns\":" << timing.wait_ns
                  << ",\"merge_ns\":" << timing.merge_ns
                  << ",\"host_bytes\":" << bytes.host_bytes << ",\"device_bytes\":" << bytes.device_bytes
                  << ",\"pinned_bytes\":" << bytes.pinned_bytes
                  << ",\"peak_pinned_bytes\":" << bytes.peak_pinned_bytes
                  << ",\"prepare_h2d_bytes\":" << bytes.prepare_h2d_bytes
                  << ",\"h2d_bytes\":" << bytes.h2d_bytes << ",\"d2h_bytes\":" << bytes.d2h_bytes
                  << ",\"max_abs_error\":" << max_abs_error << ",\"rms_error\":" << rms_error << "}\n";
    }
};

void measure(Options o, unsigned tokens) {
    const AttentionShape shape{.tokens = tokens, .width = width};
    const unsigned seed = (0x91ac1e5u ^ tokens) + o.session * 0x9e3779b9u;
    std::mt19937 data(seed), random_order(seed ^ 0xe25c41bfu);
    // Exact binary fractions give identical inputs independent of the
    // standard library's implementation of uniform_real_distribution.
    auto fill = [&](auto& buffer) {
        for (float& x : buffer) x = (int(data() % 4097) - 2048) / 1024.f;
    };
    std::vector<float> k(tokens * width), v(k.size());
    fill(k);
    fill(v);
    std::vector<std::array<float, width>> queries(warmup + o.samples);
    std::vector<std::vector<double>> references;
    for (auto& q : queries) {
        fill(q);
        references.push_back(attention_reference(shape, q, k, v));
    }

    Plan cpu({tokens}), resident({0, Tail::resident}), streaming({0, Tail::streaming});
    Plan split({tokens / 2, o.gpu ? Tail::resident : Tail::cpu});
    std::vector<Plan*> plans{&cpu, &split};
    std::vector<Arm> arms{{"cpu_only", cpu}};
    if (o.gpu) {
        plans.insert(plans.end(), {&resident, &streaming});
        arms.push_back({"gpu_resident", resident});
        arms.push_back({"gpu_streaming", streaming});
        arms.push_back({"split_sequential", split});
        arms.push_back({"split_concurrent", split, Schedule::concurrent});
    } else {
        arms.push_back({"cpu_split", split});
    }
    std::shuffle(plans.begin(), plans.end(), random_order);
    for (unsigned i = 0; i < plans.size(); ++i) {
        auto& p = *plans[i];
        p.order = i;
        p.storage = SplitAttention::storage(shape, p.placement);
        const auto start = Clock::now();
        p.instance = std::make_unique<SplitAttention>(shape, p.placement, k, v);
        p.prepare_ns = elapsed(start);
    }
    std::vector<unsigned> order(arms.size());
    std::iota(order.begin(), order.end(), 0u);
    std::vector<Sample> results;
    results.reserve(arms.size() * o.samples);
    for (unsigned i = 0; i < queries.size(); ++i) {
        std::shuffle(order.begin(), order.end(), random_order);
        for (unsigned j = 0; j < order.size(); ++j) {
            auto& arm = arms[order[j]];
            std::array<float, width> out;
            out.fill(std::numeric_limits<float>::quiet_NaN());
            const auto start = Clock::now();
            const auto timing = arm.plan.instance->run(queries[i], out, arm.schedule);
            const auto ns = elapsed(start);
            if (!i) arm.first_call_ns = ns;
            double max_error = 0, sum_squares = 0;
            for (size_t d = 0; d < width; ++d) {
                const double e = std::abs(out[d] - references[i][d]);
                if (!std::isfinite(e) || e > 5e-5 + 2e-4 * std::abs(references[i][d]))
                    throw std::runtime_error("attention reference mismatch");
                max_error = std::max(max_error, e);
                sum_squares += e * e;
            }
            if (i >= warmup)
                results.push_back({i - warmup, j, arm, ns, timing, max_error,
                                   std::sqrt(sum_squares / width)});
        }
    }
    for (const auto& result : results) result.print(o, tokens, seed);
}
} // namespace

int main(int argc, char** argv) try {
    const auto o = options(argc, argv);
    std::cout << std::setprecision(10);
    std::array sizes{128u, 1024u, 8192u, 32768u};
    std::mt19937 order(o.session ^ 0x8af13547u);
    std::shuffle(sizes.begin(), sizes.end(), order);
    for (auto n : sizes) measure(o, n);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
