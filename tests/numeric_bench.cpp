// Measure one native call per sample. Prepare the plans, input and reference
// first. Alternate the order of each pair and check both outputs after timing.
#include <axon/math.hpp>
#include <axon/numeric.hpp>
#include "../src/numeric_kernel.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace axon::math;
using Clock = std::chrono::steady_clock;
using std::size_t;
constexpr std::array choices{NumericKernel::baseline, NumericKernel::automatic};

template<class T>
void require_close(const std::vector<T>& actual, const std::vector<T>& expected, double tolerance) {
    for (size_t i = 0; i < actual.size(); ++i)
        if (!(std::abs(actual[i] - expected[i]) <= tolerance))
            throw std::runtime_error("incorrect numeric benchmark result");
}

void pairs(auto&& before, auto&& run, auto&& verify, auto&& record, const char* candidate = "auto") {
    for (int trial = -4; trial < 40; ++trial) {
        for (int position = 0; position < 2; ++position) {
            const int mode = (trial + position) % 2 != 0;
            before();
            const auto start = Clock::now();
            const int status = run(mode);
            const auto elapsed = Clock::now() - start;
            if (status) throw std::runtime_error("numeric benchmark call failed");
            verify();
            if (trial >= 0) {
                record(mode);
                std::cout << ',' << trial << ',' << (mode ? candidate : "baseline") << ','
                          << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count() << '\n';
            }
        }
    }
}

template<Real T>
void matrices(size_t m, size_t n, size_t k) {
    std::minstd_rand random(114);
    std::vector<T> a(m * k), b(k * n), out(m * n), reference(m * n);
    auto sample = [&] { return (int(random() % 2049) - 1024) / T(1024); };
    std::ranges::generate(a, sample);
    std::ranges::generate(b, sample);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double dot = 0;
            for (size_t p = 0; p < k; ++p)
                dot += double(a[i * k + p]) * b[p * n + j];
            reference[i * n + j] = static_cast<T>(dot);
        }
    }
    pairs([&] { std::ranges::fill(out, std::numeric_limits<T>::quiet_NaN()); },
          [&](int mode) { return matmul<T>({a, m, k}, {b, k, n}, out, choices[mode]); },
          [&] { require_close(out, reference, k * std::numeric_limits<T>::epsilon()); },
          [&](int mode) {
              std::cout << "matmul," << sizeof(T) * 8 << ',' << m << ',' << n << ',' << k
                        << ",0," << matmul_path<T>(m, n, k, choices[mode]);
          });
}

template<Real T>
void transform(size_t n, bool inverse) {
    using Complex = std::complex<T>;
    std::minstd_rand random(41);
    std::vector<T> roots(n);
    std::vector<Complex> input(n), output(n);
    for (auto& z : input)
        z = Complex{(int(random() % 2001) - 1000) / T(1000), (int(random() % 2001) - 1000) / T(1000)};
    // Each prepare call needs writable storage, kept unchanged afterwards.
    std::vector<T> auto_roots(n);
    const std::array plans{FftPlan<T>::prepare(roots, choices[0]).value(),
                           FftPlan<T>::prepare(auto_roots, choices[1]).value()};
    auto reference = input;
    if (inverse ? plans[0].ifft(reference) : plans[0].fft(reference))
        throw std::runtime_error("baseline FFT failed");
    const double tol = 16 * std::numeric_limits<T>::epsilon() * (inverse ? 1.0 : std::sqrt(n));
    pairs([&] { std::ranges::copy(input, output.begin()); },
          [&](int mode) { return inverse ? plans[mode].ifft(output) : plans[mode].fft(output); },
          [&] { require_close(output, reference, tol); },
          [&](int mode) {
              std::cout << (inverse ? "ifft," : "fft,") << sizeof(T) * 8 << ",1," << n << ",0,"
                        << plans[mode].workspace_bytes() << ',' << plans[mode].path();
          });
}

template<Real T>
void real_transforms(size_t n) {
    using Complex = std::complex<T>;
    std::minstd_rand random(41);
    std::vector<T> signal(n), restored(n), roots(n), auto_roots(n);
    for (auto& sample : signal) sample = (int(random() % 2001) - 1000) / T(1000);
    const std::array plans{FftPlan<T>::prepare(roots, choices[0]).value(),
                           FftPlan<T>::prepare(auto_roots, choices[1]).value()};
    std::vector<Complex> reference(signal.begin(), signal.end());
    if (plans[0].fft(reference)) throw std::runtime_error("complex FFT reference failed");
    reference.resize(plans[0].bins());
    std::vector<Complex> bins(reference.size());
    const double eps = 16 * std::numeric_limits<T>::epsilon();
    for (bool inverse : {false, true}) {
        pairs([] {},
              [&](int mode) {
                  return inverse ? plans[mode].irfft(reference, restored) : plans[mode].rfft(signal, bins);
              },
              [&] {
                  if (inverse) require_close(restored, signal, eps);
                  else require_close(bins, reference, eps * std::sqrt(n));
              },
              [&](int mode) {
                  std::cout << (inverse ? "irfft," : "rfft,") << sizeof(T) * 8 << ",1," << n << ",0,"
                            << plans[mode].workspace_bytes() << ',' << plans[mode].real_path();
              });
    }
}

template<Real T>
void scalar_case(unsigned op, size_t m, size_t n, size_t k) {
    constexpr const char* operations[]{"", "matmul", "fft", "ifft", "rfft", "irfft"};
    const bool matrix = op == AXON_NUMERIC_MATMUL;
    const bool complex = op == AXON_NUMERIC_FFT || op == AXON_NUMERIC_IFFT;
    auto s = axon::numeric_options(op, 8 * sizeof(T), n);
    s.m = m;
    s.k = s.lda = k;
    s.ldb = matrix ? n : 0;
    s.inplace = complex;
    const auto trials = axon::detail::scalar_trials(s);
    s.kernel = AXON_MATH_KERNEL_BASELINE;
    const auto baseline = axon::detail::bind_numeric_kernel(s);
    if (!baseline.run) throw std::runtime_error("scalar reference unavailable");
    const size_t bins = 2 * (n / 2 + 1);
    std::vector<T> a(matrix ? m * k : complex ? 2 * n : op == AXON_NUMERIC_IRFFT ? bins : n);
    std::vector<T> b(k * n), table(matrix ? 0 : n);
    std::vector<T> out(matrix ? m * n : complex ? 2 * n : op == AXON_NUMERIC_RFFT ? bins : n);
    std::minstd_rand random(114);
    auto sample = [&] { return (int(random() % 2049) - 1024) / T(1024); };
    std::ranges::generate(a, sample);
    std::ranges::generate(b, sample);
    if (!matrix) FftPlan<T>::prepare(table, NumericKernel::baseline).value();
    auto reset = [&] {
        if (complex) std::ranges::copy(a, out.begin());
        else std::ranges::fill(out, std::numeric_limits<T>::quiet_NaN());
    };
    auto run = [&](const auto& kernel) {
        kernel.run(s, table.data(), complex ? out.data() : a.data(), b.data(), out.data());
        return AXON_OK;
    };
    reset();
    run(baseline);
    const auto expected = out;
    auto verify = [&] {
        if (out != expected) throw std::runtime_error("scalar benchmark mismatch");
    };
    auto record = [&](const char* candidate, const char* path) {
        std::cout << (matrix && n == 1 ? "gemv" : operations[op]) << ',' << s.precision
                  << ',' << m << ',' << n << ',' << k << ',' << candidate << ',' << path;
    };
    for (unsigned i = 0; i < trials.count; ++i) {
        const auto& candidate = trials.entries[i];
        pairs(reset, [&](int mode) { return run(mode ? candidate : baseline); }, verify,
              [&](int mode) { record(candidate.name, mode ? candidate.name : baseline.name); }, "trial");
    }
    if (!complex) return;
    // Time phases separately from the paired runs. Clock and indirect-call
    // overhead make these diagnostic samples unsuitable for kernel selection.
    axon::detail::FftPhases phases;
    if (!axon::detail::axon_fft_phases_v1(s, phases, sizeof(phases)))
        throw std::runtime_error("scalar FFT phases unavailable");
    for (int trial = -4; trial < 40; ++trial) {
        reset();
        auto time = [&](auto phase) {
            const auto start = Clock::now();
            phase(out.data(), table.data(), n);
            return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        };
        const auto permutation = time(phases.permutation);
        const auto butterflies = time(phases.butterflies);
        const auto normalization = phases.normalization ? time(phases.normalization) : 0;
        verify();
        if (trial < 0) continue;
        auto report = [&](const char* name, auto ns) {
            record(name, baseline.name);
            std::cout << ',' << trial << ",phase," << ns << '\n';
        };
        report("permutation", permutation);
        report("butterflies", butterflies);
        if (phases.normalization) report("normalization", normalization);
    }
}

template<Real T>
void scalar_suite(bool large) {
    for (size_t n : {16, 32, 64, 128, 256}) {
        if (!large && n > 64) break;
        scalar_case<T>(AXON_NUMERIC_MATMUL, n, n, n);
    }
    scalar_case<T>(AXON_NUMERIC_MATMUL, 37, 67, 113);
    scalar_case<T>(AXON_NUMERIC_MATMUL, 64, 1, 256);
    scalar_case<T>(AXON_NUMERIC_MATMUL, 257, 1, 257);
    for (size_t n : {256, 1024, 4096})
        for (auto op : {AXON_NUMERIC_FFT, AXON_NUMERIC_IFFT, AXON_NUMERIC_RFFT, AXON_NUMERIC_IRFFT})
            scalar_case<T>(op, 0, n, 0);
}

bool gemv_pairs(size_t m, size_t k, size_t pad) {
    auto shape = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    shape.m = m;
    shape.k = k;
    shape.lda = k + pad;
    shape.ldb = 1;
    const auto control = axon::detail::bind_numeric_kernel(shape);
    const auto trial = axon::detail::gemv_pairs_kernel(shape);
    if (!trial.run) {
        std::cerr << "AVX2/FMA pair candidate unavailable\n";
        return false;
    }
    std::minstd_rand random(114);
    std::vector<float> a((m - 1) * shape.lda + k), b(k), out(m), reference(m);
    auto sample = [&] { return (int(random() % 4097) - 2048) / 1234.f; };
    std::ranges::generate(a, sample);
    std::ranges::generate(b, sample);
    control.run(shape, nullptr, a.data(), b.data(), reference.data());
    pairs([&] { std::ranges::fill(out, std::numeric_limits<float>::quiet_NaN()); },
          [&](int mode) {
              (mode ? trial : control).run(shape, nullptr, a.data(), b.data(), out.data());
              return AXON_OK;
          },
          [&] {
              if (std::memcmp(out.data(), reference.data(), m * sizeof(float)))
                  throw std::runtime_error("GEMV candidate changed the reference bits");
          },
          [&](int mode) {
              std::cout << "gemv,32," << m << ",1," << k << ',' << shape.lda << ','
                        << (mode ? trial : control).name;
          }, "trial");
    return true;
}

template<Real T>
bool wide_matrices(size_t m, size_t n, size_t k) {
    auto shape = axon::numeric_options(AXON_NUMERIC_MATMUL, 8 * sizeof(T), n);
    shape.m = m;
    shape.k = shape.lda = k;
    shape.ldb = n;
    const auto control = axon::detail::bind_numeric_kernel(shape);
    const char* why;
    if (!axon::detail::avx512_kernel(shape, 4, &why).run) {
        std::cerr << "AVX-512F GEMM unavailable: " << why << '\n';
        return false;
    }
    if (std::string_view(control.name) != "avx2_fma")
        throw std::runtime_error("missing AVX2 FMA control");
    // These dyadic products and their partial sums are exact for both
    // precisions. Include masked tails without a tolerance advantage.
    std::minstd_rand random(114);
    std::vector<T> a(m * k), b(k * n), out(m * n), reference(m * n);
    auto sample = [&] { return (int(random() % 17) - 8) / T(8); };
    std::ranges::generate(a, sample);
    std::ranges::generate(b, sample);
    for (size_t i = 0; i < m; ++i)
        for (size_t p = 0; p < k; ++p)
            for (size_t j = 0; j < n; ++j)
                reference[i*n + j] += a[i*k + p] * b[p*n + j];
    for (unsigned rows : {4, 6, 8}) {
        const auto trial = axon::detail::avx512_kernel(shape, rows);
        if (!trial.run) throw std::runtime_error("missing wide GEMM trial");
        pairs([&] { std::ranges::fill(out, std::numeric_limits<T>::quiet_NaN()); },
              [&](int mode) {
                  (mode ? trial : control).run(shape, nullptr, a.data(), b.data(), out.data());
                  return AXON_OK;
              },
              [&] { if (out != reference) throw std::runtime_error("wide GEMM result mismatch"); },
              [&](int mode) {
                  std::cout << "matmul," << shape.precision << ',' << m << ',' << n << ',' << k
                            << ',' << trial.name << ',' << (mode ? trial : control).name;
              }, "trial");
    }
    return true;
}

template<Real T>
void run() {
    for (size_t n : {8, 32, 64, 128, 256}) matrices<T>(n, n, n);
    matrices<T>(37, 67, 113);
    for (size_t n : {16, 32, 64, 256, 1024, 4096, 16384}) {
        for (bool inverse : {false, true}) transform<T>(n, inverse);
        real_transforms<T>(n);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 1) {
        const std::string_view mode = argv[1];
        if (argc == 2 && mode == "--gemv-pairs") {
            std::cout << "op,bits,m,n,k,lda,path,pair,mode,ns\n";
            for (size_t m : {2, 7, 32, 513, 1024})
                for (size_t k : {33, 65, 96, 128, 129, 192, 257, 513})
                    for (size_t pad : {0, 3})
                        if (!gemv_pairs(m, k, pad)) return 77;
            return 0;
        }
        if (argc == 2 && mode == "--wide") {
            std::cout << "op,bits,m,n,k,comparison,path,pair,mode,ns\n";
            for (size_t n : {63, 64, 65, 127, 128, 129}) {
                const size_t side = n < 100 ? 64 : 128;
                if (!wide_matrices<float>(side, n, side) || !wide_matrices<double>(side, n, side))
                    return 77;
            }
            return wide_matrices<float>(37, 67, 113) && wide_matrices<double>(37, 67, 113) ? 0 : 77;
        }
        if (argc != 2 || (mode != "--scalar" && mode != "--scalar-large")) {
            std::cerr << "usage: axon_numeric_bench [--scalar|--scalar-large|--wide|--gemv-pairs]\n";
            return 2;
        }
        std::cout << "op,bits,m,n,k,comparison,path,pair,mode,ns\n";
        scalar_suite<float>(mode == "--scalar-large");
        scalar_suite<double>(mode == "--scalar-large");
        return 0;
    }
    std::cout << "op,bits,m,n,k,workspace_bytes,path,pair,mode,ns\n";
    run<float>();
    run<double>();
}
