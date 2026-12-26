// Measure one native call per sample. Prepare the plans, input and reference
// first. Alternate the order of each pair and check both outputs after timing.
#include <axon/math.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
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

void pairs(auto&& before, auto&& run, auto&& verify, auto&& record) {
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
                std::cout << ',' << trial << ',' << (mode ? "auto" : "baseline") << ','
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
void run() {
    for (size_t n : {8, 32, 64, 128, 256}) matrices<T>(n, n, n);
    matrices<T>(37, 67, 113);
    for (size_t n : {16, 32, 64, 256, 1024, 4096, 16384}) {
        for (bool inverse : {false, true}) transform<T>(n, inverse);
        real_transforms<T>(n);
    }
}
}  // namespace

int main() {
    std::cout << "op,bits,m,n,k,workspace_bytes,path,pair,mode,ns\n";
    run<float>();
    run<double>();
}
