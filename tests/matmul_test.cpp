#include <axon/math.h>
#include "../src/numeric_kernel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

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
std::string_view expected_path(uint32_t kernel, size_t m, size_t n, size_t k, size_t bs) {
    if (kernel == AXON_MATH_KERNEL_BASELINE) return "baseline";
    const auto supported = axon_math_kernels_v1(1);
    const bool avx = supported & AXON_MATH_KERNEL_AVX2;
    const bool neon = (supported & AXON_MATH_KERNEL_NEON) && (sizeof(T) == 4 || sizeof(void*) == 8);
    if ((!kernel || kernel == AXON_MATH_KERNEL_AVX2) && avx) {
        const bool gemv = n == 1 && bs == 1 && k >= 64 / sizeof(T);
        if (!gemv && (m < 4 || n < 32 / sizeof(T))) return "baseline";
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("fma")) return gemv ? "gemv_avx2_fma" : "avx2_fma";
#endif
        return gemv ? "gemv_avx2" : "avx2";
    }
    if ((!kernel || kernel == AXON_MATH_KERNEL_NEON) && neon) {
        if (n == 1 && bs == 1 && k >= 32 / sizeof(T)) return "gemv_neon";
        return n < 16 / sizeof(T) ? "baseline" : "neon";
    }
    return kernel ? "invalid" : "baseline";
}

template<class T>
void compare(auto multiply, auto path, size_t m, size_t n, size_t k, size_t padding) {
    constexpr T guard = -1000;
    const size_t as = k + padding, bs = n + 2 * padding;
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
        const auto selected = expected_path<T>(kernel, m, n, k, bs);
        check(expected_path<T>(kernel, m, n, k, n) == path(m, n, k, kernel), "wrong packed path");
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
    for (size_t n : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65}) {
        compare<T>(multiply, path, 1, n, 1, 0);
        compare<T>(multiply, path, 3, n, 7, 2);
        compare<T>(multiply, path, 4, n, 9, 0);
        compare<T>(multiply, path, 5, n, 11, 3);
    }
    for (size_t k : {63, 64, 65, 129}) compare<T>(multiply, path, 9, 79, k, 1);
    compare<T>(multiply, path, 5, 17, 65, 512);
    for (size_t k : {4, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 253, 255, 256, 257, 512, 1024, 1033}) {
        compare<T>(multiply, path, 1, 1, k, 0);
        compare<T>(multiply, path, 5, 1, k, 0);
        compare<T>(multiply, path, 4, 1, k, 2);
    }
    const auto query = sizeof(T) == 4 ? axon_math_matmul_path_f32_v2 : axon_math_matmul_path_f64_v2;
    check(query(1,1,33,32,1,0) == "invalid"sv && query(1,1,33,33,0,0) == "invalid"sv,
          "GEMV stride validation");
}

}  // namespace

int main() {
    exercise<float>(axon_math_matmul_f32_v1, axon_math_matmul_path_f32_v1);
    exercise<double>(axon_math_matmul_f64_v1, axon_math_matmul_path_f64_v1);
    std::cout << "PASS matmul f32=" << axon_math_matmul_path_f32_v1(8, 16, 8, 0)
              << " f64=" << axon_math_matmul_path_f64_v1(8, 16, 8, 0) << '\n';
}
