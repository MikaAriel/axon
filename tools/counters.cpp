#include <axon/counters.hpp>
#include <axon/runtime.hpp>
#include <axon/math/kernel.hpp>
#include <axon/memory/pool.hpp>

#ifdef AXON_CACHEGRIND
#include <valgrind/cachegrind.h>
#endif

#include <algorithm>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace axon;
using std::string_view;

struct Options {
    string_view workload = "all";
    math::Kernel kernel = math::preferred();
    std::size_t iterations = 2048, columns = 256, bytes = 1024, simultaneous = 8;
    bool pmu = true, preferred = true;
    unsigned precision = 32;
};

std::size_t positive(string_view text, std::size_t upper) {
    std::size_t number{};
    const auto end = text.data() + text.size();
    auto [ptr, ec] = std::from_chars(text.data(), end, number);
    if (ec != std::errc{} || ptr != end || !number || number > upper)
        throw std::invalid_argument("invalid size or iteration count, see --help");
    return number;
}

// The optional Cachegrind markers exclude setup, warmup and reporting.
counters::Report timed(const Options& options, auto&& run) {
    return counters::measure([&] {
#ifdef AXON_CACHEGRIND
        CACHEGRIND_START_INSTRUMENTATION;
#endif
        run();
#ifdef AXON_CACHEGRIND
        CACHEGRIND_STOP_INSTRUMENTATION;
#endif
    }, options.pmu);
}

void print(const Options& o, string_view workload, const counters::Report& report,
           std::uint64_t checksum, const char* selected = nullptr) {
    const bool math_work = workload == "math" || selected;
    auto kernel = o.kernel == math::Kernel::avx2 ? "avx2" :
                  o.kernel == math::Kernel::neon ? "neon" : "baseline";
    if (selected) kernel = selected;
    for (const auto& e : report.events) {
        std::cout << workload << ',' << (math_work ? kernel : "") << ',' << o.iterations << ','
                  << o.iterations * (math_work ? 1 : o.simultaneous) << ','
                  << (math_work ? o.columns : 0) << ',' << (math_work ? 0 : o.bytes) << ','
                  << (math_work ? 0 : o.simultaneous) << ',' << report.elapsed_ns << ','
                  << checksum << ',' << e.event << ',' << e.status() << ',' << e.error << ',';
        if (e.raw) std::cout << *e.raw;
        std::cout << ',';
        if (o.pmu && !e.error) std::cout << e.enabled_ns;
        std::cout << ',';
        if (o.pmu && !e.error) std::cout << e.running_ns;
        std::cout << ',';
        if (auto value = e.scaled()) std::cout << std::setprecision(18) << *value;
        std::cout << '\n';
        if (!o.pmu) break;
    }
}

void run_math(const Options& o) {
    using Value = std::int64_t;
    const auto count = 8 * o.columns;
    std::vector<Value> input(count), output(count), expected(count);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = (i * 7 + i / o.columns) % 11 < 4 ? -1 : static_cast<Value>(i + 1);
        const auto previous = i < o.columns ? 0 : expected[i - o.columns];
        expected[i] = input[i] > 0 ? input[i] : previous;
    }
    const axon_i64_view view{sizeof(view), 1, input.data(), count * sizeof(Value),
                                8, o.columns, o.columns * sizeof(Value), sizeof(Value)};
    auto fill = [&] {
        if (math::fill_forward(o.kernel, &view, nullptr, 0, output.data(), count) != AXON_OK)
            throw std::runtime_error("math kernel failed");
    };
    fill();
    if (output != expected) throw std::runtime_error("incorrect kernel warmup");
    std::uint64_t checksum = 0;
    const auto report = timed(o, [&] {
        for (std::size_t i = 0; i < o.iterations; ++i) {
            fill();
            checksum += output[i % count];
        }
    });
    if (output != expected) throw std::runtime_error("incorrect kernel output");
    print(o, "math", report, checksum);
}

template<class T>
void run_product(const Options& o) {
    const auto k = o.columns, n = o.workload == "gemv" ? 1 : k;
    if (k > 1024) throw std::invalid_argument("matrix dimension must be in 1..1024");
    RuntimeOptions options;
    options.numeric_only = true;
    options.optimization = Optimization::manual;
    Runtime runtime(options);
    runtime.initialize();
    auto op = numeric_options(AXON_NUMERIC_MATMUL, sizeof(T) * 8, n);
    op.provider = AXON_NUMERIC_AXON;
    op.k = op.m = k;
    if (!o.preferred) {
        op.kernel = o.kernel == math::Kernel::avx2 ? AXON_MATH_KERNEL_AVX2 :
                    o.kernel == math::Kernel::neon ? AXON_MATH_KERNEL_NEON : AXON_MATH_KERNEL_BASELINE;
    }
    const auto plan = runtime.prepare_numeric(op);
    std::vector<T> a(k * k, T(1)), b(k * n, T(1)), out(k * n);
    auto run = [&] {
        if (plan.execute(a.data(), a.size(), b.data(), b.size(), out.data(), out.size()))
            throw std::runtime_error("matmul failed");
    };
    auto verify = [&] {
        if (!std::ranges::all_of(out, [&](T x) { return x == static_cast<T>(k); }))
            throw std::runtime_error("incorrect matmul result");
    };
    run();
    verify();
    std::uint64_t checksum = 0;
    const auto report = timed(o, [&] {
        for (std::size_t i = 0; i < o.iterations; ++i) {
            run();
            checksum += static_cast<std::uint64_t>(out[i % out.size()]);
        }
    });
    verify();
    const auto label = std::string(o.workload) + (sizeof(T) == 4 ? "_f32" : "_f64");
    print(o, label, report, checksum, plan.kernel_name());
}

void run_frames(const Options& o, string_view workload) {
    constexpr auto alignment = memory::block_alignment;
    const auto block = (o.bytes + alignment - 1) / alignment * alignment;
    const memory::SizeClass size{block, o.simultaneous, o.simultaneous};
    std::optional<memory::Pool> pool;
    if (workload == "pool") pool = memory::Pool{size};
    if (workload == "local") pool = memory::Pool::local({size});
    std::vector<bulk::Frame> held;
    held.reserve(o.simultaneous);
    std::size_t offset = 0;
    const auto written = (o.bytes + 1) / 2;
    std::byte marker{};
    const bulk::Producer fill = [&](auto data) {
        std::fill_n(data.data() + offset, written, marker);
    };
    auto burst = [&](std::size_t n) {
        offset = n % 2 ? o.bytes - written : 0;
        for (std::size_t i = 0; i < o.simultaneous; ++i) {
            marker = std::byte(i + 1);
            if (pool) {
                auto frame = pool->try_frame(o.bytes, fill);
                if (!frame) throw std::runtime_error("frame pool exhausted");
                held.push_back(std::move(*frame));
            } else {
                std::vector<std::byte> data(o.bytes);
                fill(data);
                held.emplace_back(std::move(data));
            }
        }
        std::uint64_t sum = 0;
        for (std::size_t i = 0; i < held.size(); ++i) {
            const auto data = held[i].bytes();
            if (data.size() != o.bytes || data[offset] != std::byte(i + 1) ||
                (o.bytes > 1 && data[offset ? 0 : o.bytes - 1] != std::byte{}))
                throw std::runtime_error("incorrect frame contents");
            for (std::size_t j = 0; j < data.size(); j += 64)
                sum += std::to_integer<unsigned>(data[j]);
        }
        held.clear();
        return sum;
    };
    const auto even = burst(0);
    const auto odd = burst(1);
    std::uint64_t checksum = 0;
    const auto report = timed(o, [&] {
        for (std::size_t i = 0; i < o.iterations; ++i) checksum += burst(i);
    });
    if (checksum != even * ((o.iterations + 1) / 2) + odd * (o.iterations / 2))
        throw std::runtime_error("incorrect frame checksum");
    if (pool) {
        const auto stats = pool->stats();
        if (stats.misses || stats.growths || stats.in_use_blocks ||
            stats.hits != (o.iterations + 2) * o.simultaneous)
            throw std::runtime_error("incorrect frame pool usage");
    }
    print(o, workload, report, checksum);
}
}  // namespace

int main(int argc, char** argv) try {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const string_view arg(argv[i]);
        auto next = [&]() -> string_view {
            if (++i >= argc) throw std::invalid_argument("missing argument");
            return argv[i];
        };
        if (arg == "--help") {
            std::cout << "axon_counters [--workload all|math|gemm|gemv|heap|pool|local] [--precision 32|64] [--no-pmu]\n"
                         "  [--kernel preferred|baseline|avx2|neon] [--columns 1..4096]\n"
                         "  [--bytes 1..65536] [--simultaneous 1..64] [--iterations 1..1000000]\n"
                         "GEMM/GEMV use a square matrix (--columns 1..1024). Select explicitly, excluded from all.\n";
            return 0;
        } else if (arg == "--no-pmu") o.pmu = false;
        else if (arg == "--precision") {
            o.precision = positive(next(), 64);
            if (o.precision != 32 && o.precision != 64) throw std::invalid_argument("invalid precision");
        }
        else if (arg == "--iterations") o.iterations = positive(next(), 1000000);
        else if (arg == "--columns") o.columns = positive(next(), 4096);
        else if (arg == "--bytes" || arg == "--frame-bytes") o.bytes = positive(next(), 65536);
        else if (arg == "--simultaneous") o.simultaneous = positive(next(), 64);
        else if (arg == "--workload") {
            o.workload = next();
            if (o.workload != "all" && o.workload != "math" && o.workload != "heap" &&
                o.workload != "gemm" && o.workload != "gemv" && o.workload != "pool" && o.workload != "local")
                throw std::invalid_argument("unknown workload");
        } else if (arg == "--kernel") {
            auto value = next();
            o.preferred = value == "preferred";
            if (value == "preferred") o.kernel = math::preferred();
            else if (value == "baseline") o.kernel = math::Kernel::baseline;
            else if (value == "avx2") o.kernel = math::Kernel::avx2;
            else if (value == "neon") o.kernel = math::Kernel::neon;
            else throw std::invalid_argument("unknown math kernel");
            if (!math::supported(o.kernel)) throw std::invalid_argument("unsupported math kernel");
        } else throw std::invalid_argument("unknown option, see --help");
    }
    std::cout << "workload,kernel,iterations,operations,columns,frame_bytes,simultaneous,"
                 "elapsed_ns,checksum,event,status,errno,raw,enabled_ns,running_ns,scaled\n";
    if (o.workload == "all" || o.workload == "math") run_math(o);
    if (o.workload == "gemm" || o.workload == "gemv") {
        if (o.precision == 32) run_product<float>(o);
        else run_product<double>(o);
    }
    for (auto name : {"heap", "pool", "local"})
        if (o.workload == "all" || o.workload == name) run_frames(o, name);
} catch (const std::exception& e) {
    std::cerr << "axon_counters: " << e.what() << '\n';
    return 1;
}
