// One fresh process per scenario. Measure prepared C++ calls, excluding
// reference construction, correctness checks and worker creation.
#include <axon/math.hpp>
#include <axon/runtime.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <dlfcn.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <string_view>
#include <sys/resource.h>
#include <thread>

namespace {
using namespace axon;
using namespace std::chrono;
using Clock = steady_clock;
using std::size_t;
using Timings = std::array<std::uint64_t, 40>;
constexpr std::string_view operations[]{"", "matmul", "fft", "ifft", "rfft", "irfft"};
constexpr std::string_view providers[]{"auto", "axon", "openblas", "onemkl"};

unsigned id(const auto& names, std::string_view name) {
    auto it = std::ranges::find(names, name);
    if (name.empty() || it == std::end(names)) throw std::invalid_argument("unknown benchmark option");
    return static_cast<unsigned>(it - std::begin(names));
}

unsigned number(std::string_view arg) {
    unsigned n{};
    const auto end = arg.data() + arg.size();
    auto [pos, ec] = std::from_chars(arg.data(), end, n);
    if (ec != std::errc{} || pos != end || !n) throw std::invalid_argument("expected positive integer");
    return n;
}

std::uint64_t elapsed(Clock::time_point start) {
    return duration_cast<nanoseconds>(Clock::now() - start).count();
}

long peak() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("getrusage failed");
    return usage.ru_maxrss;
}

auto threads() {
    return std::ranges::distance(std::filesystem::directory_iterator("/proc/self/task"));
}

std::string own_path() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(axon_math_build_id_v1), &info) || !info.dli_fname)
        throw std::runtime_error("cannot locate AXON Math");
    return std::filesystem::canonical(info.dli_fname);
}

template<class T>
const char* path(const NumericPlan& plan) {
    const auto& s = plan.options();
    if (plan.provider() != AXON_NUMERIC_AXON) return s.op == AXON_NUMERIC_MATMUL ? "cblas" : "dfti";
    if (s.op == AXON_NUMERIC_MATMUL) return math::matmul_path<T>(s.n, s.n, s.n);
    if (s.op >= AXON_NUMERIC_RFFT)
        return (sizeof(T) == 4 ? axon_math_rfft_path_f32_v1 : axon_math_rfft_path_f64_v1)(s.n, s.kernel);
    return (sizeof(T) == 4 ? axon_math_fft_path_f32_v1 : axon_math_fft_path_f64_v1)(s.n, s.kernel);
}

template<class T>
struct Data {
    std::vector<T> a, b, reference;
    std::vector<std::vector<T>> outputs;
    double tolerance{}, error{};

    explicit Data(const NumericOptions& s) {
        const auto n = static_cast<size_t>(s.n);
        if (s.op == AXON_NUMERIC_MATMUL) matrix(n);
        else transform(n, s.op);
        outputs.resize(s.slots);
        for (auto& output : outputs) output.resize(reference.size(), std::numeric_limits<T>::quiet_NaN());
    }

    void matrix(size_t n) {
        a.resize(n * n);
        b.resize(n * n);
        reference.resize(n * n);
        std::minstd_rand random(77);
        auto value = [&] { return (int(random() % 2049) - 1024) / T{1024}; };
        std::ranges::generate(a, value);
        std::ranges::generate(b, value);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                long double sum = 0, absolute = 0;
                for (size_t k = 0; k < n; ++k) {
                    const auto term = static_cast<long double>(a[i * n + k]) * b[k * n + j];
                    sum += term;
                    absolute += std::abs(term);
                }
                reference[i * n + j] = static_cast<T>(sum);
                tolerance = std::max(tolerance, double(absolute) * (2 * n + 1) * std::numeric_limits<T>::epsilon());
            }
        }
    }

    // Independent DFT of a shifted impulse, or one nonzero inverse bin.
    void transform(size_t n, unsigned op) {
        const bool real_in = op == AXON_NUMERIC_RFFT, real_out = op == AXON_NUMERIC_IRFFT;
        const bool inverse = real_out || op == AXON_NUMERIC_IFFT;
        const size_t bins = 2 * (n / 2 + 1), q = n > 1 ? 1 : 0;
        a.resize(real_in ? n : real_out ? bins : 2 * n);
        reference.resize(real_out ? n : real_in ? bins : 2 * n);
        const auto re = T{0.75}, im = real_in || (real_out && n <= 2) ? T{} : T{0.5};
        a[real_in ? q : 2 * q] = re;
        if (!real_in) a[2 * q + 1] = im;
        const auto scale = (inverse ? 1.0L / n : 1.0L) * (real_out && n > 2 ? 2 : 1);
        for (size_t j = 0; j < (real_in ? n / 2 + 1 : n); ++j) {
            const auto angle = (inverse ? 2 : -2) * std::numbers::pi_v<long double> * j / n;
            const auto c = std::cos(angle), sn = std::sin(angle);
            reference[real_out ? j : 2 * j] = static_cast<T>(scale * (re * c - im * sn));
            if (!real_out) reference[2 * j + 1] = static_cast<T>(scale * (im * c + re * sn));
        }
        tolerance = 8 * std::numeric_limits<T>::epsilon() * std::bit_width(n) * scale;
    }

    int call(const NumericPlan& plan, unsigned i) noexcept {
        return plan.execute(a.data(), a.size(), b.empty() ? nullptr : b.data(), b.size(),
                            outputs[i].data(), outputs[i].size());
    }

    void verify(unsigned i, int status) {
        if (status) throw std::runtime_error("numeric call failed");
        for (size_t j = 0; j < reference.size(); ++j) {
            const double diff = std::abs(double(reference[j]) - outputs[i][j]);
            if (!(diff <= tolerance)) throw std::runtime_error("incorrect numeric output");
            error = std::max(error, diff);
        }
    }
};

// Shared immutable inputs, one disjoint output per worker. Each duration
// includes both barriers and all simultaneous calls. Worker 0 is the caller.
Timings concurrent(const NumericPlan& plan, auto& data, std::ptrdiff_t& count) {
    const auto n = plan.options().slots;
    Timings batch;
    std::barrier gate(n);
    std::vector<int> status(n);
    std::vector<std::jthread> workers;
    try {
        for (unsigned i = 1; i < n; ++i) {
            workers.emplace_back([&, i] {
                for (size_t j = 0; j < batch.size(); ++j) {
                    gate.arrive_and_wait();
                    status[i] |= data.call(plan, i);
                    gate.arrive_and_wait();
                }
            });
        }
        count = threads();
    } catch (...) {
        for (size_t i = workers.size(); i < n; ++i) gate.arrive_and_drop();
        throw;
    }
    for (auto& ns : batch) {
        const auto start = Clock::now();
        gate.arrive_and_wait();
        status[0] |= data.call(plan, 0);
        gate.arrive_and_wait();
        ns = elapsed(start);
    }
    for (unsigned i = 0; i < n; ++i) data.verify(i, status[i]);
    return batch;
}

void quantiles(Timings samples) {
    std::ranges::sort(samples);
    std::cout << std::midpoint(samples[19], samples[20]) << ',' << samples[37] << ',';
}

template<class T>
void run(NumericOptions s) {
    Data<T> data(s);
    const auto before = peak();
    auto start = Clock::now();
    Runtime runtime({.optimization = s.provider ? Optimization::manual : Optimization::automatic,
                     .profile = Profile::embedded, .backend = Parallel::serial,
                     .max_threads = 1, .shapes = {{1, 1, 8, 8, 0, 1}}});
    runtime.initialize();
    const auto runtime_ns = elapsed(start);
    start = Clock::now();
    auto plan = runtime.prepare_numeric(s);
    const auto prepare = elapsed(start);
    const auto prepared = peak();
    if (s.provider && plan.provider() != s.provider) throw std::runtime_error("wrong provider");
    auto once = [&] {
        const auto begin = Clock::now();
        const auto rc = data.call(plan, 0);
        const auto ns = elapsed(begin);
        data.verify(0, rc);
        return ns;
    };
    const auto first = once();
    const auto first_peak = peak();
    const auto first_threads = threads();
    Timings samples;
    std::ranges::generate(samples, once);
    const auto repeat = peak();
    std::this_thread::sleep_for(10ms);
    const auto idle = once();
    auto thread_count = first_threads;
    const auto batch = s.slots == 1 ? samples : concurrent(plan, data, thread_count);
    const auto maximum = peak();
    const auto bytes = (data.a.size() + data.b.size() + (s.slots + 1) * data.reference.size()) * sizeof(T);
    const auto module = plan.provider() == AXON_NUMERIC_AXON ? own_path() : plan.module_path();
    const auto library = plan.provider() == AXON_NUMERIC_AXON ? module : plan.library_path();
    if (module.empty() || library.empty()) throw std::runtime_error("missing provider origin");
    std::cout << operations[s.op] << ',' << s.precision << ',' << s.n << ',' << providers[s.provider] << ','
              << providers[plan.provider()] << ',' << path<T>(plan) << ',' << std::quoted(module, '"', '"')
              << ',' << std::quoted(library, '"', '"') << ',' << s.slots << ',' << runtime_ns << ','
              << prepare << ',' << first << ',';
    quantiles(samples);
    std::cout << idle << ',';
    quantiles(batch);
    std::cout << bytes << ',' << before << ',' << prepared << ',' << first_peak << ',' << repeat << ','
              << maximum << ',' << first_threads << ',' << thread_count << ',' << std::setprecision(10)
              << data.error << ',' << data.tolerance << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--header") {
        std::cout << "op,bits,n,requested,provider,path,module,library,concurrency,runtime_ns,prepare_ns,"
                     "first_ns,p50_ns,p95_ns,idle10ms_ns,batch_p50_ns,batch_p95_ns,data_bytes,base_peak_kib,"
                     "prepare_peak_kib,first_peak_kib,repeat_peak_kib,peak_kib,threads_first,threads_batch,"
                     "max_abs_error,tolerance\n";
        return 0;
    }
    if (argc < 5 || argc > 6)
        throw std::invalid_argument("usage: axon_numeric_provider_bench OP 32|64 N PROVIDER [CONCURRENCY]");
    auto s = numeric_options(id(operations, argv[1]), number(argv[2]), number(argv[3]));
    s.provider = id(providers, argv[4]);
    s.slots = argc == 6 ? number(argv[5]) : 1;
    if (s.slots > 64 || (s.precision != 32 && s.precision != 64))
        throw std::invalid_argument("expected FP32 or FP64, concurrency 1..64");
    if (s.op == AXON_NUMERIC_MATMUL) {
        if (s.n > 4096) throw std::invalid_argument("benchmark matrix size must be <= 4096");
        s.m = s.k = s.n;
    } else if (!std::has_single_bit(s.n) || s.n > 1u << 20) {
        throw std::invalid_argument("benchmark FFT size must be a power of two <= 1048576");
    }
    if (s.precision == 32) run<float>(s);
    else run<double>(s);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
