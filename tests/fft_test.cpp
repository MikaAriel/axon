#include <axon/math.h>
#include "../src/numeric_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace std::literals;
using u64 = std::uint64_t;
constexpr std::array<unsigned, 4> kernels{
    AXON_MATH_KERNEL_AUTO, AXON_MATH_KERNEL_BASELINE, AXON_MATH_KERNEL_AVX2, AXON_MATH_KERNEL_NEON};

void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("FFT test line " + std::to_string(where.line()));
}

// Compute the DFT sum independently, with a full cycle of reference roots.
template<class T>
std::vector<long double> dft(const T* data, std::size_t n, bool inverse) {
    using Complex = std::complex<long double>;
    std::vector<Complex> roots(n);
    for (std::size_t j = 0; j < n; ++j)
        roots[j] = std::polar(1.L, (inverse ? 2 : -2) * std::numbers::pi_v<long double> * j / n);
    std::vector<long double> result(2 * n);
    for (std::size_t k = 0; k < n; ++k) {
        Complex sum{};
        for (std::size_t j = 0; j < n; ++j)
            sum += Complex(data[2 * j], data[2 * j + 1]) * roots[j * k % n];
        result[2 * k] = sum.real() / (inverse ? n : 1);
        result[2 * k + 1] = sum.imag() / (inverse ? n : 1);
    }
    return result;
}

template<class T>
void compare(auto prepare, auto fft, auto path, std::size_t n) {
    // Leave the payload deliberately offset relative to a SIMD boundary.
    constexpr T guard = -1987;
    std::vector<T> storage(n + 2, guard), input(2 * n + 2, guard);
    T* table = storage.data() + 1;
    std::minstd_rand rng(71);
    for (std::size_t i = 1; i <= 2 * n; ++i)
        input[i] = static_cast<T>(static_cast<int>(rng() % 2049) - 1024) / 1024;
    check(prepare(n, table, n) == AXON_OK);
    check(storage.front() == guard && storage.back() == guard);
    const auto prepared = storage;
    constexpr auto eps = std::numeric_limits<T>::epsilon();
    for (bool inverse : {false, true}) {
        std::vector<long double> reference;
        if (n <= 128) reference = dft(input.data() + 1, n, inverse);
        const auto tolerance = 20 * eps * std::sqrt(n) / (inverse ? n : 1);
        for (auto kernel : kernels) {
            auto output = input;
            auto* data = output.data() + 1;
            const std::string_view selected = path(n, kernel);
            const bool available = kernel == 0 || (axon_math_kernels_v1(1) & kernel);
#if !defined(__aarch64__)
            const bool unsupported = kernel == AXON_MATH_KERNEL_NEON && sizeof(T) == 8;
#else
            constexpr bool unsupported = false;
#endif
            const int status = fft(n, table, n, data, 2 * n, inverse, kernel);
            axon_numeric_options_v1 shape{};
            shape.struct_size = sizeof(shape);
            shape.abi_version = 1;
            shape.op = inverse ? AXON_NUMERIC_IFFT : AXON_NUMERIC_FFT;
            shape.n = n;
            shape.precision = sizeof(T) * 8;
            shape.kernel = kernel;
            const auto bound = axon::detail::bind_numeric_kernel(shape);
            check(bound.name == selected);
            if (!available || unsupported) {
                check(!bound.run);
                check(selected == "invalid" && status == AXON_INTERNAL && output == input);
                continue;
            }
            check(status == AXON_OK && selected != "invalid" && bound.run);
            const auto permutation = std::string_view(bound.permutation);
            if (n <= 2) check(permutation == "none");
#if defined(__aarch64__) || (defined(__arm__) && __ARM_ARCH >= 7)
            else check(permutation == "rbit");
#else
            else check(permutation == "ctz" || permutation == "bmi1_bmi2");
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (permutation == "bmi1_bmi2")
                check(__builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2"));
            check(bound.fused == (selected == "avx2" && __builtin_cpu_supports("fma")));
#elif defined(__aarch64__)
            check(bound.fused == (selected == "neon"));
#else
            check(!bound.fused);
#endif
            // The separate destination should be identical to the public
            // in-place call, including both canaries. The input stays intact.
            const auto source = input;
            std::vector<T> separate(input.size(), guard);
            bound.run(shape, table, input.data() + 1, nullptr, separate.data() + 1);
            check(separate == output && input == source);
            if (kernel == AXON_MATH_KERNEL_BASELINE) {
                check(!axon::detail::scalar_trials(shape).count);
                shape.kernel = AXON_MATH_KERNEL_AUTO;
                const auto trials = axon::detail::scalar_trials(shape);
                const unsigned tiles = (n > 128) + (n > 256) + (n > 512);
                check(trials.count == tiles + (inverse && n >= 8));
                for (unsigned i = 0; i < trials.count; ++i) {
                    for (unsigned in_place : {0u, 1u}) {
                        shape.inplace = in_place;
                        auto actual = input;
                        if (!in_place) std::fill_n(actual.data() + 1, 2 * n, guard);
                        trials.entries[i].run(shape, table, (in_place ? actual : input).data() + 1,
                                              nullptr, actual.data() + 1);
                        check(actual == output && input == source && storage == prepared);
                    }
                }
            }

            if (n < 16 || kernel == AXON_MATH_KERNEL_BASELINE) check(selected == "baseline");
            else if (kernel == AXON_MATH_KERNEL_AVX2) check(selected == "avx2");
            else if (kernel == AXON_MATH_KERNEL_NEON) check(selected == "neon");
            else if (path(n, AXON_MATH_KERNEL_AVX2) != "invalid"sv)
                check(selected == (sizeof(T) == 4 && n == 16 ? "baseline" : "avx2"));
            else if (path(n, AXON_MATH_KERNEL_NEON) != "invalid"sv) check(selected == "neon");
            else check(selected == "baseline");
            check(output.front() == guard && output.back() == guard && storage == prepared);
            for (std::size_t i = 0; i < reference.size(); ++i)
                check(std::abs(reference[i] - data[i]) <= tolerance);
            check(fft(n, table, n, data, 2 * n, !inverse, kernel) == AXON_OK);
            check(output.front() == guard && output.back() == guard && storage == prepared);
            for (std::size_t i = 1; i <= 2 * n; ++i)
                check(std::abs(output[i] - input[i]) <= 20 * eps);
        }
    }
}

template<class T>
void invalid(auto prepare, auto fft, auto path) {
    std::array<T, 48> buffer;
    buffer.fill(17);
    const auto original = buffer;
    auto* a = buffer.data();
    auto* b = a + 16;
    auto* unaligned = reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(a) + 1);
    auto* wrapping = reinterpret_cast<T*>(UINTPTR_MAX - (alignof(T) - 1));
    for (u64 n : {0, 3, 5, 6, 15}) {
        check(prepare(n, a, n) == AXON_BAD_LAYOUT);
        check(fft(n, a, n, b, 2 * n, 0, 0) == AXON_BAD_LAYOUT);
        check(path(n, 0) == "invalid"sv);
    }
    constexpr auto huge = (u64{1} << (8 * sizeof(std::ptrdiff_t) - 1)) / (2 * sizeof(T));
    check(prepare(huge, a, huge) == AXON_OVERFLOW);
    check(fft(huge, a, huge, b, 2 * huge, 0, 0) == AXON_OVERFLOW);
    check(path(huge, 0) == "invalid"sv);
    check(prepare(16, wrapping, 16) == AXON_OVERFLOW);
    check(fft(16, wrapping, 16, b, 32, 0, 0) == AXON_OVERFLOW);
    check(fft(16, a, 16, wrapping, 32, 0, 0) == AXON_OVERFLOW);
    for (auto* p : std::array<T*, 2>{nullptr, unaligned}) {
        check(prepare(16, p, 16) == AXON_BAD_LAYOUT);
        check(fft(16, p, 16, b, 32, 0, 0) == AXON_BAD_LAYOUT);
        check(fft(16, a, 16, p, 32, 0, 0) == AXON_BAD_LAYOUT);
    }
    for (auto count : {15u, 17u}) {
        check(prepare(16, a, count) == AXON_BAD_LAYOUT);
        check(fft(16, a, count, b, 32, 0, 0) == AXON_BAD_LAYOUT);
        check(fft(16, a, 16, b, 2 * count, 0, 0) == AXON_BAD_LAYOUT);
    }
    check(fft(16, a, 16, b, 32, 2, 0) == AXON_BAD_LAYOUT);
    check(fft(16, a, 16, b - 1, 32, 0, 0) == AXON_ALIAS);
    check(fft(16, a + 31, 16, a, 32, 1, 0) == AXON_ALIAS);
    check(fft(16, a, 16, a, 32, 0, 0) == AXON_ALIAS);
    for (auto bad : {3, 8, 99}) {
        check(fft(16, a, 16, b, 32, 0, bad) == AXON_INTERNAL);
        check(path(16, bad) == "invalid"sv);
    }
    check(buffer == original);
    check(prepare(16, a, 16) == AXON_OK);
    check(fft(16, a, 16, b, 32, 0, 0) == AXON_OK);
    check(b[0] == 16 * 17 && b[1] == 16 * 17);
    check(std::all_of(b + 2, b + 32, [](T value) { return value == 0; }));
}

template<class T>
void real_cases(auto prepare, auto rfft, auto path, auto real_path, std::size_t n) {
    const auto count = 2 * (n / 2 + 1);
    constexpr auto eps = std::numeric_limits<T>::epsilon();
    std::vector<T> table(n), input(n), full(2 * n), bins(count + 2, -42), result(n + 2, -71);
    check(prepare(n, table.data(), n) == AXON_OK);
    for (std::size_t i = 0; i < n; ++i)
        full[2 * i] = input[i] = static_cast<T>(std::cos(i * 0.37) + std::sin(i * 1.07));
    const auto original = input, prepared = table;
    std::vector<long double> reference;
    if (n <= 128) reference = dft(full.data(), n, false);
    for (auto kernel : kernels) {
        const std::string_view selected = real_path(n, kernel);
        check(selected == path(n > 1 ? n / 2 : 1, kernel));
        const auto previous = bins;
        auto* spectrum = bins.data() + 1;
        int status = rfft(n, table.data(), n, input.data(), n, spectrum, count, 0, kernel);
        if (selected == "invalid") {
            check(status == AXON_INTERNAL && bins == previous);
            continue;
        }
        check(status == AXON_OK && input == original && bins.front() == -42 && bins.back() == -42);
        check(spectrum[1] == 0 && spectrum[count - 1] == 0);
        for (std::size_t i = 0; i < count && !reference.empty(); ++i)
            check(std::abs(reference[i] - spectrum[i]) <= 24 * eps * std::sqrt(n));
        spectrum[1] = 157;
        spectrum[count - 1] = 701;  // Imaginary DC and Nyquist values are ignored.
        const auto packed = bins;
        check(rfft(n, table.data(), n, spectrum, count, result.data() + 1, n, 1, kernel) == AXON_OK);
        check(table == prepared && bins == packed && result.front() == -71 && result.back() == -71);
        if (kernel == AXON_MATH_KERNEL_BASELINE) {
            axon_numeric_options shape = AXON_NUMERIC_OPTIONS_INIT;
            shape.precision = sizeof(T) * 8;
            shape.n = n;
            for (auto op : {AXON_NUMERIC_RFFT, AXON_NUMERIC_IRFFT}) {
                shape.op = op;
                const bool inverse = op == AXON_NUMERIC_IRFFT;
                const auto trials = axon::detail::scalar_trials(shape);
                const unsigned tiles = (n > 256) + (n > 512) + (n > 1024);
                check(trials.count == tiles + (inverse && n >= 16));
                auto expected = inverse ? result : bins;
                if (!inverse) expected[2] = expected[count] = 0;
                for (unsigned i = 0; i < trials.count; ++i) {
                    auto actual = expected;
                    std::fill(actual.begin() + 1, actual.end() - 1, std::numeric_limits<T>::quiet_NaN());
                    trials.entries[i].run(shape, table.data(), inverse ? spectrum : input.data(),
                                          nullptr, actual.data() + 1);
                    check(actual == expected && table == prepared && input == original && bins == packed);
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i)
            check(std::abs(result[i + 1] - input[i]) <= 24 * eps);
    }
}

// Probe either side of packet boundaries and the conjugate mirror without
// generating the input spectrum through AXON's forward transform.
template<class T>
void single_bin(auto prepare, auto rfft, auto path) {
    for (unsigned n : {32u, 64u, 1024u}) {
        std::vector<T> roots(n + 2, T{-19}), bins(n + 4, T{-23}), time(n + 2, T{-17});
        check(prepare(n, roots.data() + 1, n) == AXON_OK);
        const auto table = roots;
        auto* x = bins.data() + 1;
        const unsigned width = 16 / sizeof(T);
        for (auto k : {1u, width - 1, width, width + 1, n/4 - 1, n/4, n/4 + 1, n/2 - width, n/2 - 1}) {
            std::fill_n(x, n + 2, T{});
            x[2*k] = T{0.5};
            x[2*k + 1] = T{-0.75};
            x[1] = x[n + 1] = T{777}; // DC and Nyquist imaginary values must be ignored.
            const auto input = bins;
            for (auto kernel : kernels) {
                if (path(n, kernel) == "invalid"sv) continue;
                std::fill_n(time.data() + 1, n, std::numeric_limits<T>::quiet_NaN());
                check(rfft(n, roots.data() + 1, n, x, n + 2, time.data() + 1, n, 1, kernel) == AXON_OK);
                check(roots == table && bins == input && time.front() == -17 && time.back() == -17);
                for (unsigned j = 0; j < n; ++j) {
                    const long double angle = 2 * std::numbers::pi_v<long double> * ((j*k) % n) / n;
                    const long double expected = (std::cos(angle) + 1.5L*std::sin(angle)) / n;
                    check(std::abs(time[j+1] - expected) <= 32 * std::numeric_limits<T>::epsilon() / n);
                }
            }
        }
    }
}

template<class T>
void invalid_real(auto rfft, auto path) {
    std::array<T, 50> storage{};
    const auto original = storage;
    auto* table = storage.data();
    auto* a = table + 16;
    auto* b = a + 16;
    check(path(5, 0) == "invalid"sv && path(16, 3) == "invalid"sv);
    check(rfft(5, table, 5, a, 5, b, 6, 0, 0) == AXON_BAD_LAYOUT);
    check(rfft(16, table, 16, a, 16, b, 18, 0, 3) == AXON_INTERNAL);
    check(rfft(16, table, 16, a, 16, b, 18, 2, 0) == AXON_BAD_LAYOUT);
    check(rfft(16, table, 16, a, 16, b, 17, 0, 0) == AXON_BAD_LAYOUT);
    check(rfft(16, table, 16, b, 17, a, 16, 1, 0) == AXON_BAD_LAYOUT);
    check(rfft(16, table, 16, nullptr, 16, b, 18, 0, 0) == AXON_BAD_LAYOUT);
    check(rfft(16, table, 16, a, 16, nullptr, 18, 0, 0) == AXON_BAD_LAYOUT);
    check(rfft(16, table, 16, a - 1, 16, b, 18, 0, 0) == AXON_ALIAS);
    check(rfft(16, table, 16, a, 16, b - 1, 18, 0, 0) == AXON_ALIAS);
    check(rfft(16, table, 16, b, 18, a - 1, 16, 1, 0) == AXON_ALIAS);
    auto* wrapping = reinterpret_cast<T*>(UINTPTR_MAX - (alignof(T) - 1));
    check(rfft(16, table, 16, a, 16, wrapping, 18, 0, 0) == AXON_OVERFLOW);
    check(storage == original);
}

template<class T>
void suite(auto prepare, auto fft, auto path, auto rfft, auto real_path) {
    axon_numeric_options_v1 shape{};
    shape.struct_size = sizeof(shape);
    shape.abi_version = 1;
    shape.precision = sizeof(T) * 8;
    shape.op = AXON_NUMERIC_RFFT;
    shape.n = 4;
    axon::detail::NumericKernel descriptor;
    check(!axon::detail::axon_bind_fft_kernel_v1(shape, descriptor, sizeof(descriptor) - 1));
    shape.inplace = 1;
    check(!axon::detail::bind_numeric_kernel(shape).run);
    shape.inplace = 0;
    shape.n = 3;
    check(!axon::detail::bind_numeric_kernel(shape).run);
    invalid<T>(prepare, fft, path);
    invalid_real<T>(rfft, real_path);
    single_bin<T>(prepare, rfft, real_path);
    for (auto n : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536}) {
        compare<T>(prepare, fft, path, n);
        real_cases<T>(prepare, rfft, path, real_path, n);
    }
}
} // namespace

int main() {
    suite<float>(axon_math_fft_prepare_f32_v1, axon_math_fft_f32_v1, axon_math_fft_path_f32_v1,
                 axon_math_rfft_f32_v1, axon_math_rfft_path_f32_v1);
    suite<double>(axon_math_fft_prepare_f64_v1, axon_math_fft_f64_v1, axon_math_fft_path_f64_v1,
                  axon_math_rfft_f64_v1, axon_math_rfft_path_f64_v1);
    std::cout << "PASS complex/real FFT reference DFT, round trips, preflight, f32="
              << axon_math_fft_path_f32_v1(256, 0) << " f64=" << axon_math_fft_path_f64_v1(256, 0) << '\n';
}
