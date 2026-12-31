#include <axon/math.h>
#include "../src/numeric_kernel.hpp"
#include "../src/numeric_panels.hpp"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using std::size_t;
using std::uint32_t;
using std::uint64_t;
using namespace std::literals;

void check(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}

constexpr std::array<uint32_t, 7> kernels{
    AXON_MATH_KERNEL_AUTO, AXON_MATH_KERNEL_BASELINE, AXON_MATH_KERNEL_AVX2,
    AXON_MATH_KERNEL_NEON, AXON_MATH_KERNEL_MASK,
    AXON_MATH_KERNEL_AVX2 | AXON_MATH_KERNEL_NEON, UINT32_MAX
};

template<class T>
std::string_view expected_path(uint32_t kernel, size_t m, size_t n, size_t k, size_t as, size_t bs) {
    if (kernel == AXON_MATH_KERNEL_BASELINE) return "baseline";
#ifdef AXON_ARMV6_TILES
    if (!kernel && m == n && k == n && as == n && bs == n) {
        if (n == 16 || n == 32) return "scalar_2x4";
        if (n == 64) return "scalar_2x4_kn32";
    }
#endif
    const auto supported = axon_math_kernels_v1(1);
    const bool avx = supported & AXON_MATH_KERNEL_AVX2;
    const bool neon = (supported & AXON_MATH_KERNEL_NEON) && (sizeof(T) == 4 || sizeof(void*) == 8);
    const bool packed = n == 1 && as == k && bs == 1 && m >= 8;
    if ((!kernel || kernel == AXON_MATH_KERNEL_AVX2) && avx) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (packed && (k == 2 || k == 3 || k == 4 || (sizeof(T) == 4 && k == 8)))
            return __builtin_cpu_supports("fma") ? "gemv_short_avx2_fma" : "gemv_short_avx2";
#endif
        if (sizeof(T) == 4 && m >= 6 && n >= 2 && n <= 7 && k >= 7 && k <= 64) return "narrow_avx2";
        const bool gemv = n == 1 && bs == 1 && k >= 64 / sizeof(T);
        if (!gemv && (m < 4 || n < 32 / sizeof(T))) return "baseline";
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("fma")) return gemv ? "gemv_avx2_fma" : "avx2_fma";
#endif
        return gemv ? "gemv_avx2" : "avx2";
    }
    if ((!kernel || kernel == AXON_MATH_KERNEL_NEON) && neon) {
        if (packed && (k == 2 || k == 3 || k == 4)) return "gemv_short_neon";
        if (n == 1 && bs == 1 && k >= 32 / sizeof(T)) return "gemv_neon";
        return n < 16 / sizeof(T) ? "baseline" : "neon";
    }
    if (!kernel && packed && k >= 2 && k <= 4) return "gemv_short_scalar";
    return kernel ? "invalid" : "baseline";
}

template<class T>
void compare(auto multiply, auto path, size_t m, size_t n, size_t k, size_t padding, bool pad_b = true) {
    constexpr T guard = -1000;
    const size_t as = k + padding, bs = n + (pad_b ? 2 * padding : 0);
    const size_t ac = (m - 1) * as + k, bc = (k - 1) * bs + n;
    // Offsets defeat SIMD alignment. No space follows the last input element.
    std::vector<T> a(ac + 1, guard), b(bc + 1, guard);
    for (size_t i = 0; i < m; ++i)
        for (size_t p = 0; p < k; ++p)
            a[1 + i * as + p] = T(int((13 * i + p) % 41) - 20) / T(11);
    for (size_t p = 0; p < k; ++p)
        for (size_t j = 0; j < n; ++j)
            b[1 + p * bs + j] = T(int((7 * p + 17 * j) % 37) - 18) / T(7);
    const auto original_a = a, original_b = b;
    std::vector<long double> expected(m * n), scale(m * n);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            for (size_t p = 0; p < k; ++p) {
                const auto term = static_cast<long double>(a[1 + i * as + p]) * b[1 + p * bs + j];
                expected[i * n + j] += term;
                scale[i * n + j] += std::abs(term);
            }
        }
    }
    for (const auto kernel : kernels) {
        const auto selected = expected_path<T>(kernel, m, n, k, as, bs);
        check(expected_path<T>(kernel, m, n, k, k, n) == path(m, n, k, kernel), "wrong packed path");
        auto query = sizeof(T) == 4 ? axon_math_matmul_path_f32_v2 : axon_math_matmul_path_f64_v2;
        check(selected == query(m, n, k, as, bs, kernel), "wrong strided path");
        axon_numeric_options_v1 shape{};
        shape.struct_size = sizeof(shape);
        shape.abi_version = 1;
        shape.op = AXON_NUMERIC_MATMUL;
        shape.precision = 8 * sizeof(T);
        shape.m = m; shape.n = n; shape.k = k; shape.lda = as; shape.ldb = bs; shape.kernel = kernel;
        axon::detail::NumericKernel descriptor;
        check(!axon::detail::axon_bind_matmul_kernel_v1(shape, descriptor, 1), "accepted bad ABI");
        const bool ok = axon::detail::axon_bind_matmul_kernel_v1(shape, descriptor, sizeof(descriptor));
        check(ok == (selected != "invalid") && selected == descriptor.name, "prepared path mismatch");
        check(!selected.ends_with("_fma") || descriptor.fused, "fused diagnostic mismatch");
        const bool available = selected != "invalid";
        std::vector<T> result(m * n + 2, guard);
        if (available) std::fill_n(result.data() + 1, m * n, std::numeric_limits<T>::quiet_NaN());
        const auto code = multiply(m, n, k, a.data() + 1, ac, as, b.data() + 1, bc, bs,
                                   result.data() + 1, m * n, kernel);
        check(code == (available ? AXON_OK : AXON_INTERNAL), "wrong matmul status");
        check(result.front() == guard && result.back() == guard, "wrote beyond output");
        for (size_t idx = 0; idx < expected.size(); ++idx) {
            if (!available) check(result[idx + 1] == guard, "unsupported kernel wrote output");
            else {
                const auto tolerance = (k + 2) * std::numeric_limits<T>::epsilon() * (scale[idx] + 1);
                check(std::abs(result[idx + 1] - expected[idx]) <= tolerance, "dot product mismatch");
            }
        }
        check(a == original_a && b == original_b, "changed input");
        if (selected.starts_with("gemv_short_")) {
#ifdef __aarch64__
            check(descriptor.fused == (selected == "gemv_short_neon"), "AArch64 short GEMV FMA diagnostic");
#else
            check(descriptor.fused == selected.ends_with("_fma"), "short GEMV FMA diagnostic");
#endif
            std::vector<T> prepared(m * n);
            descriptor.run(shape, nullptr, a.data() + 1, b.data() + 1, prepared.data());
            check(std::equal(prepared.begin(), prepared.end(), result.begin() + 1), "prepared short GEMV");
        }
        if (kernel == AXON_MATH_KERNEL_BASELINE) {
            check(!axon::detail::scalar_trials(shape).count, "forced baseline has challengers");
            shape.kernel = AXON_MATH_KERNEL_AUTO;
            const auto trials = axon::detail::scalar_trials(shape);
            unsigned expected_count = n == 1 ? unsigned(m >= 2) : 1;
            if (m >= 2 && n >= 2) ++expected_count;
            if (m >= 2 && n >= 4) {
                ++expected_count;
                if (std::max(k, n) > 32) ++expected_count;
                if (std::max(k, n) > 64) ++expected_count;
            }
            check(trials.count == expected_count, "missing scalar tile");
            for (unsigned i = 0; i < trials.count; ++i) {
                const auto& candidate = trials.entries[i];
                auto actual = result;
                std::fill_n(actual.data() + 1, m * n, std::numeric_limits<T>::quiet_NaN());
                candidate.run(shape, nullptr, a.data() + 1, b.data() + 1, actual.data() + 1);
                check(actual == result && a == original_a && b == original_b, candidate.name);
            }
        }
    }
}

// Put the final scalar immediately before an inaccessible page. Ordinary
// vector guards cannot detect an extra read whose result is then masked.
template<class T>
class Guarded {
    size_t size;
    char* base;
public:
    T* data;
    explicit Guarded(size_t count) {
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        size = ((count * sizeof(T) + page - 1) / page + 1) * page;
        base = static_cast<char*>(mmap(nullptr, size, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        check(base != MAP_FAILED, "guard allocation");
        auto* end = base + size - page;
        if (mprotect(end, page, PROT_NONE) != 0) {
            munmap(base, size);
            throw std::runtime_error("guard protection");
        }
        data = reinterpret_cast<T*>(end - count * sizeof(T));
    }
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
    ~Guarded() { munmap(base, size); }
};

template<class T>
void check_boundaries(auto multiply) {
    constexpr size_t m = 9, k = 65;
    for (size_t width : {2, 3, 4, 8}) {
        Guarded<T> a(m * width), b(width), out(m);
        std::fill_n(a.data, m * width, T(2));
        std::fill_n(b.data, width, T(3));
        check(multiply(m, 1, width, a.data, m * width, width, b.data, width, 1,
                       out.data, m, 0) == AXON_OK, "guarded GEMV");
        for (size_t i = 0; i < m; ++i)
            check(out.data[i] == T(6 * width), "guarded GEMV result");
    }
    // Exercise every tail width, the final single row, and a K-block reload.
    const bool avx = axon_math_kernels_v1(1) & AXON_MATH_KERNEL_AVX2;
    const size_t lanes = (avx ? 32 : 16) / sizeof(T);
    std::fenv_t environment;
    check(std::fegetenv(&environment) == 0, "read floating-point environment");
    for (size_t tail = 1; tail < lanes; ++tail) {
        const auto n = 2 * lanes + tail;
        Guarded<T> a(m * k), b(k * n), out(m * n);
        auto run = [&] {
            check(multiply(m, n, k, a.data, m * k, k, b.data, k * n, n,
                           out.data, m * n, 0) == AXON_OK, "guarded GEMM");
        };
        std::fill_n(a.data, m * k, T(1));
        std::fill_n(b.data, k * n, T(1));
        for (size_t i = 0; i < m; ++i) a.data[i * k] = std::numeric_limits<T>::infinity();
        std::feclearexcept(FE_ALL_EXCEPT);
        run();
        check(!std::fetestexcept(FE_INVALID), "inactive tail raised invalid operation");
        for (size_t i = 0; i < m * n; ++i)
            check(out.data[i] == std::numeric_limits<T>::infinity(), "lost infinity");
        b.data[n - 1] = T(0);
        run();
        check(std::isnan(out.data[m * n - 1]), "active tail lost NaN");

        // Separate multiplication rounds (1+eps)*(1-eps) to 1. A fused
        // operation would instead leave a small, nonzero residue.
        constexpr T eps = std::numeric_limits<T>::epsilon();
        std::fill_n(a.data, m * k, T(-0.0));
        std::fill_n(b.data, k * n, T(1));
        for (size_t i = 0; i < m; ++i) {
            a.data[i * k] = -1;
            a.data[i * k + k - 1] = 1 + eps;
        }
        std::fill_n(b.data + (k - 1) * n, n, 1 - eps);
        run();
        for (size_t i = 0; i < m; ++i)
            for (size_t j = n - tail; j < n; ++j)
                check(out.data[i * n + j] == T(0) && !std::signbit(out.data[i * n + j]),
                      "GEMM tail changed reduction order, contraction or signed zero");
    }
    check(std::fesetenv(&environment) == 0, "restore floating-point environment");
}

// Exercise each possible row remainder at the end of three independent
// guard pages. Packed and padded matrices have no accessible final padding.
template<class T>
void check_narrow(auto multiply, auto path) {
    std::fenv_t environment;
    check(std::fegetenv(&environment) == 0, "read narrow floating-point environment");
    for (size_t n = 2; n <= 7; ++n) {
        for (size_t k : {6, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65}) {
            compare<T>(multiply, path, 13, n, k, 0);
            compare<T>(multiply, path, 13, n, k, 1);
        }
        for (size_t m = 6; m <= 11; ++m) {
            const size_t k = 32, pad = m % 2 ? 3 : 0;
            const size_t as = k + pad, bs = n + pad;
            const size_t ac = (m - 1) * as + k, bc = (k - 1) * bs + n;
            Guarded<T> a(ac), b(bc), out(m * n);
            auto run = [&] {
                check(multiply(m, n, k, a.data, ac, as, b.data, bc, bs, out.data, m * n, 0)
                      == AXON_OK, "guarded narrow GEMM");
            };
            std::fill_n(a.data, ac, T(0));
            std::fill_n(b.data, bc, T(0));
            for (size_t p = 0; p < k; ++p) std::fill_n(b.data + p * bs, n, T(1));
            for (size_t i = 0; i < m; ++i) a.data[i * as + k - 1] = std::numeric_limits<T>::infinity();
            std::feclearexcept(FE_ALL_EXCEPT);
            run();
            check(!std::fetestexcept(FE_INVALID), "inactive narrow lane raised invalid operation");
            for (size_t i = 0; i < m * n; ++i)
                check(out.data[i] == std::numeric_limits<T>::infinity(), "narrow infinity");
            b.data[bc - 1] = T(0);
            run();
            check(std::isnan(out.data[m * n - 1]), "active narrow lane lost NaN");
            b.data[bc - 1] = T(1);
            for (size_t i = 0; i < m; ++i)
                a.data[i * as + k - 1] = i % 2 ? -std::numeric_limits<T>::max() : std::numeric_limits<T>::min();
            run();
            for (size_t i = 0; i < m * n; ++i)
                check(out.data[i] == a.data[(i / n) * as + k - 1], "narrow finite extreme");
            if (expected_path<T>(0, m, n, k, as, bs) != "narrow_avx2") continue;
            // Separate multiply/add must preserve the original scalar order.
            const T eps = std::numeric_limits<T>::epsilon();
            for (size_t i = 0; i < m; ++i) {
                a.data[i * as] = -1;
                a.data[i * as + k - 1] = 1 + eps;
            }
            std::fill_n(b.data + (k - 1) * bs, n, 1 - eps);
            run();
            for (size_t i = 0; i < m * n; ++i)
                check(out.data[i] == 0 && !std::signbit(out.data[i]), "narrow FMA contraction");
        }
    }
    check(std::fesetenv(&environment) == 0, "restore narrow floating-point environment");
}

template<class T>
void check_large_gemm(auto multiply) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!(axon_math_kernels_v1(1) & AXON_MATH_KERNEL_AVX2) || !__builtin_cpu_supports("fma")) return;
    // Include partial K and row tiles, an odd number of complete stripes,
    // a masked column tail, unaligned C, and the smallest eligible output.
    // A and B may be the very same view. Their final row has no padding.
    for (size_t n : {256, 267, 279}) {
        const size_t pitch = n + 7, span = (n - 1) * pitch + n;
        Guarded<T> input(span), output(n * n + 1);
        std::fill_n(input.data, span, std::numeric_limits<T>::quiet_NaN());
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                input.data[i * pitch + j] = T(int((i * 19 + (j % 7) * 3) % 17) - 8) / 13;
        const std::vector<T> original(input.data, input.data + span);
        std::fill_n(output.data, n * n + 1, std::numeric_limits<T>::quiet_NaN());
        check(multiply(n, n, n, input.data, span, pitch, input.data, span, pitch, output.data,
                       n * n, AXON_MATH_KERNEL_AUTO) == AXON_OK, "large GEMM failed");
        check(std::isnan(output.data[n * n]), "large GEMM overran C");
        check(std::equal(original.begin(), original.end(), input.data,
                         [](T x, T y) { return x == y || (std::isnan(x) && std::isnan(y)); }),
              "large GEMM modified an input");
        const size_t full = n - n % (32 / sizeof(T));
        for (size_t i = 0; i < n; ++i) {
            // Only seven distinct columns. Check every cell, including all
            // rows borrowed for temporary storage before they are computed.
            T fused[7]{}, tail[7]{};
            for (size_t p = 0; p < n; ++p) {
                for (size_t j = 0; j < 7; ++j) {
                    const auto a = input.data[i * pitch + p], b = input.data[p * pitch + j];
                    fused[j] = std::fma(a, b, fused[j]);
                    const volatile T product = a * b; // Reference the non-fused masked tail.
                    tail[j] += product;
                }
            }
            for (size_t j = 0; j < n; ++j)
                check(output.data[i * n + j] == (j < full ? fused[j % 7] : tail[j % 7]),
                      "large GEMM changed reduction order or tail contraction");
        }
    }
#else
    (void)multiply;
#endif
}

void check_gemv_pairs() {
    using namespace axon::detail;
    axon_numeric_options s = AXON_NUMERIC_OPTIONS_INIT;
    s.op = AXON_NUMERIC_MATMUL;
    s.precision = 32;
    s.n = s.ldb = 1;
    s.m = 7;
    s.k = s.lda = 33;
    const auto reference = bind_numeric_kernel(s);
    const bool supported = reference.name == "gemv_avx2_fma"sv;
    NumericKernel invalid;
    check(!axon_bind_gemv_pairs_kernel(s, invalid, 1), "GEMV accepted wrong ABI size");
    auto reject = [&](auto modify) {
        auto shape = s;
        modify(shape);
        check(!gemv_pairs_kernel(shape).run, "unsupported GEMV trial");
    };
    reject([](auto& x) { x.abi_version = 2; });
    reject([](auto& x) { x.precision = 64; });
    reject([](auto& x) { x.m = 1; });
    reject([](auto& x) { x.n = x.ldb = 2; });
    reject([](auto& x) { x.ldb = 2; });
    reject([](auto& x) { x.lda = x.k - 1; });
    reject([](auto& x) { x.lda = UINT64_MAX; });
    reject([](auto& x) { x.op = AXON_NUMERIC_FFT; });
    reject([](auto& x) { x.kernel = AXON_MATH_KERNEL_AVX2; });
    reject([](auto& x) { x.kernel = AXON_MATH_KERNEL_BASELINE; });
    for (size_t k : {1, 16, 31, 32, 34, 63, 64, 127, 255, 256, 512, 1024})
        reject([k](auto& x) { x.k = x.lda = k; });
    reject([](auto& x) { x.k = 513; x.lda = 520; });
    check(bool(gemv_pairs_kernel(s).run) == supported, "GEMV capability mismatch");
    if (!supported) return;

    // The two inputs may alias. Guard every last valid byte and compare
    // the full bit pattern, including signed zero and cancellation.
    std::mt19937 random(0x48e1);
    auto value = [&] {
        return std::ldexp(float(int(random() % 65537) - 32768), int(random() % 51) - 40);
    };
    for (size_t m : {2, 3, 6, 17}) {
        for (size_t k : {33, 65, 96, 97, 128, 129, 192, 257, 480, 512, 513, 1025}) {
            for (size_t pad : {0, 1, 3, 8}) {
                s.m = m;
                s.k = k;
                s.lda = k + pad;
                const auto trial = gemv_pairs_kernel(s);
                if (k >= 512 && s.lda % 8 == 0) {
                    check(!trial.run, "GEMV pointer-dependent head escaped");
                    continue;
                }
                check(trial.run && trial.fused && trial.name == "gemv_pairs_avx2_fma"sv,
                      "missing FP32 GEMV trial");
                const size_t span = (m - 1) * s.lda + k;
                Guarded<float> a(span), b(k), out(m + 1);
                std::generate_n(a.data, span, value);
                std::generate_n(b.data, k, value);
                std::vector<float> expected(m);
                auto compare_bits = [&](const float* vector) {
                    out.data[0] = -123.f;
                    std::fill_n(out.data + 1, m, std::numeric_limits<float>::quiet_NaN());
                    bind_numeric_kernel(s).run(s, nullptr, a.data, vector, expected.data());
                    trial.run(s, nullptr, a.data, vector, out.data + 1);
                    check(out.data[0] == -123.f, "GEMV overwrote prefix");
                    check(!std::memcmp(expected.data(), out.data + 1, m * sizeof(float)),
                          "GEMV reduction tree changed");
                };
                compare_bits(b.data);
                compare_bits(a.data + span - k);
                for (size_t i = 0; i < span; ++i) a.data[i] = i % 2 ? -0.f : 0.f;
                compare_bits(b.data);
                std::fill_n(b.data, k, 1.f);
                a.data[0] = std::numeric_limits<float>::quiet_NaN();
                a.data[s.lda + k - 1] = -std::numeric_limits<float>::infinity();
                trial.run(s, nullptr, a.data, b.data, out.data + 1);
                check(std::isnan(out.data[1]) && std::isinf(out.data[2]) && out.data[2] < 0,
                      "GEMV nonfinite propagation");
            }
        }
    }
}

template<class T>
bool check_wide() {
    using namespace axon::detail;
    constexpr size_t m = 15, k = 65, lanes = 64 / sizeof(T);
    axon_numeric_options shape = AXON_NUMERIC_OPTIONS_INIT;
    shape.op = AXON_NUMERIC_MATMUL;
    shape.precision = 8 * sizeof(T);
    shape.m = m;
    shape.lda = shape.k = k;
    shape.ldb = shape.n = 64;
    const char* status = nullptr;
    const auto first = avx512_kernel(shape, 4, &status);
    if (!first.run) {
        check(status == "unsupported"sv || status == "not_built"sv, "unexpected AVX-512 refusal");
        for (unsigned rows : {6, 8})
            check(!avx512_kernel(shape, rows).run, "unavailable AVX-512 candidate escaped");
        return false;
    }
    check(status == "available"sv && first.fused, "wide capability mismatch");
    check(!avx512_kernel(shape, 5).run, "invalid AVX-512 height");
    shape.kernel = AXON_MATH_KERNEL_AVX2;
    check(!avx512_kernel(shape, 4).run, "forced AVX2 gained a challenger");
    shape.kernel = AXON_MATH_KERNEL_AUTO;
    shape.ldb--;
    check(!avx512_kernel(shape, 4).run, "short AVX-512 stride");
    std::fenv_t env;
    check(!std::fegetenv(&env), "save environment");
    // Include both a final sub-packet stripe and masked lanes sharing a
    // stripe with complete packets. The last row always touches the guard.
    for (size_t tail = 0; tail < lanes; ++tail) {
        for (const size_t n : {4 * lanes + tail, 7 * lanes + tail}) {
            shape.n = n;
            const size_t as = shape.lda = k + 3, bs = shape.ldb = n + 5;
            const size_t ac = (m - 1) * as + k, bc = (k - 1) * bs + n;
            Guarded<T> a(ac), b(bc), out(m * n);
            for (unsigned rows : {4, 6, 8}) {
                const auto candidate = avx512_kernel(shape, rows);
                check(candidate.run && candidate.fused, "missing AVX-512 candidate");
                auto run = [&] {
                    std::fill_n(out.data, m * n, std::numeric_limits<T>::quiet_NaN());
                    candidate.run(shape, nullptr, a.data, b.data, out.data);
                };
                for (size_t i = 0; i < ac; ++i) a.data[i] = T(int(i % 29) - 14) / 9;
                for (size_t i = 0; i < bc; ++i) b.data[i] = T(int(i % 37) - 18) / 7;
                run();
                for (size_t i = 0; i < m; ++i) {
                    for (size_t j = 0; j < n; ++j) {
                        T dot{};
                        for (size_t p = 0; p < k; ++p)
                            dot = std::fma(a.data[i*as + p], b.data[p*bs + j], dot);
                        check(out.data[i*n + j] == dot, "AVX-512 fused reduction");
                    }
                }
                std::fill_n(a.data, ac, std::numeric_limits<T>::infinity());
                std::fill_n(b.data, bc, T(1));
                std::feclearexcept(FE_ALL_EXCEPT);
                run();
                check(!std::fetestexcept(FE_INVALID), "inactive AVX-512 lane raised FE_INVALID");
                for (size_t i = 0; i < m * n; ++i)
                    check(out.data[i] == std::numeric_limits<T>::infinity(), "AVX-512 lost infinity");
                b.data[bc - 1] = T(0);
                run();
                check(std::isnan(out.data[m*n-1]), "active AVX-512 lane lost NaN");
            }
        }
    }
    check(!std::fesetenv(&env), "restore environment");
    return true;
}

template<class T>
void check_panels(auto multiply) {
    using namespace axon::detail;
    constexpr size_t m = 13, k = 65, stripe = 256 / sizeof(T);
    // A complete stripe followed by 0..7 columns covers sub-packet compact
    // panels as well as a partial row group for both register tile sizes.
    for (size_t tail = 0; tail < 8; ++tail) {
        const auto n = stripe + tail;
        const size_t as = k + 3, bs = n + 5;
        const size_t ac = (m - 1) * as + k, bc = (k - 1) * bs + n;
        Guarded<T> a(ac), b(bc), out(m * n);
        for (size_t i = 0; i < ac; ++i) a.data[i] = T(int(i % 29) - 14) / 9;
        for (size_t i = 0; i < bc; ++i) b.data[i] = T(int(i % 37) - 18) / 7;
        std::vector<T> reference(m * n);
        auto compare = [&] {
            check(multiply(m, n, k, a.data, ac, as, b.data, bc, bs,
                           reference.data(), m * n, 0) == AXON_OK, "panel reference");
        };
        axon_numeric_options shape = AXON_NUMERIC_OPTIONS_INIT;
        shape.op = AXON_NUMERIC_MATMUL;
        shape.precision = sizeof(T) * 8;
        shape.m = m; shape.n = n; shape.k = k; shape.lda = as; shape.ldb = bs;
        check(!panel_kernel(shape, 5, PanelMode::direct).run, "invalid tile height");
        for (unsigned rows : {4u, 6u}) {
            for (auto mode : {PanelMode::direct, PanelMode::live, PanelMode::snapshot}) {
                const auto kernel = panel_kernel(shape, rows, mode);
                const auto simd = expected_path<T>(0, m, n, k, as, bs) != "baseline";
                check(bool(kernel.run) == simd, "wrong panel availability");
                if (!simd) continue;
                auto layout = panel_layout(shape, 32768, 262144, mode);
                check(layout.width == stripe && layout.depth < k, "panel test needs a K boundary");
                const auto bytes = layout.bytes(shape);
                Guarded<T> work(std::max<size_t>(bytes / sizeof(T), 1));
                if (bytes) layout.buffer = work.data;
                if (mode == PanelMode::snapshot) layout.snapshot(shape, b.data);
                compare();
                for (unsigned run = 0; run < 2; ++run) {
                    if (run) {
                        b.data[bc - 1] += 1;
                        if (mode != PanelMode::snapshot) compare();
                    }
                    std::fill_n(out.data, m * n, std::numeric_limits<T>::quiet_NaN());
                    kernel.run(shape, &layout, a.data, b.data, out.data);
                    check(std::equal(reference.begin(), reference.end(), out.data),
                          "panel changed reduction, stride or mutable input semantics");
                }
            }
        }
    }
}

template<class T>
void reject(auto multiply, auto path) {
    std::array<T, 12> a{1, 2, 3, 4}, b{5, 6, 7, 8}, c{9, 10, 11, 12};
    const auto left = a, right = b, out = c;
    auto run = [&](const T* x, const T* y, T* z, uint64_t ac = 12, uint64_t as = 2,
                   uint64_t bc = 12, uint64_t bs = 2, uint64_t cc = 4) {
        return multiply(2, 2, 2, x, ac, as, y, bc, bs, z, cc, AXON_MATH_KERNEL_AUTO);
    };
    auto* x = a.data();
    auto* y = b.data();
    auto* z = c.data();
    check(path(0, 2, 2, 0) == "invalid"sv && path(2, UINT64_MAX, 2, 0) == "invalid"sv,
          "invalid dimensions reported a kernel");
    check(multiply(0, 2, 2, x, 12, 2, y, 12, 2, z, 0, 0) == AXON_BAD_LAYOUT, "zero rows");
    check(multiply(2, 1, UINT64_MAX, x, 12, 2, y, 12, 2, z, 2, 0) == AXON_OVERFLOW,
          "dimension overflow");
    check(run(nullptr, y, z) == AXON_BAD_LAYOUT && run(x, nullptr, z) == AXON_BAD_LAYOUT &&
          run(x, y, nullptr) == AXON_BAD_LAYOUT, "null pointer");
    check(run(reinterpret_cast<const T*>(reinterpret_cast<const char*>(x) + 1), y, z) ==
          AXON_BAD_LAYOUT, "unaligned input");
    check(run(x, y, z, 12, 1) == AXON_BAD_LAYOUT && run(x, y, z, 12, 2, 12, 1) == AXON_BAD_LAYOUT,
          "overlapping rows");
    check(run(x, y, z, 5, 4) == AXON_BAD_LAYOUT && run(x, y, z, 12, 2, 6, 5) == AXON_BAD_LAYOUT,
          "insufficient input");
    for (auto count : {3u, 5u})
        check(run(x, y, z, 12, 2, 12, 2, count) == AXON_BAD_LAYOUT, "wrong output count");
    check(run(x, y, z, UINT64_MAX) == AXON_OVERFLOW &&
          run(x, y, z, 12, 2, 12, UINT64_MAX) == AXON_OVERFLOW, "extent or stride overflow");
    check(run(x, y, z, 12, PTRDIFF_MAX / sizeof(T)) == AXON_OVERFLOW, "last row overflow");
    auto* wrapping = reinterpret_cast<T*>(UINTPTR_MAX - sizeof(T) + 1);
    check(run(wrapping, y, z) == AXON_OVERFLOW && run(x, y, wrapping) == AXON_OVERFLOW,
          "address wrap");
    check(run(x, y, x + 1) == AXON_ALIAS && run(x, y, y + 1) == AXON_ALIAS &&
          run(x, y, x + 2, 12, 8) == AXON_ALIAS, "output overlaps input or padding");
    check(a == left && b == right && c == out, "write on invalid input");
    check(run(x, x, z) == AXON_OK && c[0] == 7 && c[1] == 10 && c[2] == 15 && c[3] == 22,
          "shared inputs rejected");
    axon_numeric_options shape = AXON_NUMERIC_OPTIONS_INIT;
    shape.op = AXON_NUMERIC_MATMUL;
    shape.precision = 8 * sizeof(T);
    shape.m = shape.n = shape.k = shape.lda = shape.ldb = 2;
    auto trials = axon::detail::scalar_trials(shape);
    for (unsigned i = 0; i < trials.count; ++i) {
        auto result = out;
        trials.entries[i].run(shape, nullptr, x, x, result.data());
        check(result == c && a == left, "shared inputs changed");
    }
    shape.lda = 1;
    check(!axon::detail::scalar_trials(shape).count, "invalid trial stride");
}

template<class T>
void exercise(auto multiply, auto path) {
    reject<T>(multiply, path);
    check_boundaries<T>(multiply);
    check_narrow<T>(multiply, path);
    check_large_gemm<T>(multiply);
    check_panels<T>(multiply);
    for (size_t n : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129}) {
        compare<T>(multiply, path, 1, n, 1, 0);
        compare<T>(multiply, path, 3, n, 7, 2);
        compare<T>(multiply, path, 4, n, 9, 0);
        compare<T>(multiply, path, 5, n, 11, 3);
    }
    for (size_t n : {16, 32, 64}) {
        compare<T>(multiply, path, n, n, n, 0);
        compare<T>(multiply, path, n, n, n, 1);
    }
    for (size_t k : {63, 64, 65, 129}) compare<T>(multiply, path, 9, 79, k, 1);
    compare<T>(multiply, path, 5, 17, 65, 512);
    for (size_t k : {1, 2, 3, 4, 5, 7, 8, 9}) {
        for (size_t m : {1, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 256, 257})
            compare<T>(multiply, path, m, 1, k, 0);
        compare<T>(multiply, path, 17, 1, k, 3, false);
        compare<T>(multiply, path, 17, 1, k, 3);
    }
    for (size_t k : {2, 3, 4, 8}) {
        // The vector can point into the matrix, including its last row.
        std::vector<T> a(17 * k), output(17);
        for (size_t i = 0; i < a.size(); ++i) a[i] = T(i % 13);
        const auto before = a;
        check(multiply(17, 1, k, a.data(), a.size(), k, a.data() + 16 * k, k, 1,
                       output.data(), output.size(), 0) == AXON_OK, "short GEMV shared input");
        for (size_t i = 0; i < 17; ++i) {
            T sum{};
            for (size_t j = 0; j < k; ++j) sum += before[i * k + j] * before[16 * k + j];
            check(output[i] == sum, "short GEMV shared result");
        }
        check(a == before, "short GEMV changed shared input");
    }
    for (size_t k : {4, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 253, 255, 256, 257, 512, 1024, 1033}) {
        compare<T>(multiply, path, 1, 1, k, 0);
        compare<T>(multiply, path, 5, 1, k, 0);
        compare<T>(multiply, path, 4, 1, k, 2);
        if (k >= 31 && k <= 33)
            for (size_t m : {3, 4, 7, 8, 9, 256, 257})
                compare<T>(multiply, path, m, 1, k, 1, false);
    }
    const auto query = sizeof(T) == 4 ? axon_math_matmul_path_f32_v2 : axon_math_matmul_path_f64_v2;
    check(query(1,1,33,32,1,0) == "invalid"sv && query(1,1,33,33,0,0) == "invalid"sv,
          "GEMV stride validation");
}

}  // namespace

int main() {
    exercise<float>(axon_math_matmul_f32_v1, axon_math_matmul_path_f32_v1);
    exercise<double>(axon_math_matmul_f64_v1, axon_math_matmul_path_f64_v1);
    check_gemv_pairs();
    const bool wide = check_wide<float>();
    check(wide == check_wide<double>(), "inconsistent AVX-512 availability");
    std::cout << "PASS matmul f32=" << axon_math_matmul_path_f32_v1(8, 16, 8, 0)
              << " f64=" << axon_math_matmul_path_f64_v1(8, 16, 8, 0)
              << " avx512=" << (wide ? "verified" : "unavailable") << '\n';
}
