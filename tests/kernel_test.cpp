#include <axon/math/kernel.hpp>

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__linux__) && (defined(__arm__) || defined(__aarch64__))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace {
using axon::math::Kernel;
using axon::math::fill_forward;
using axon::math::path;
using axon::math::preferred;
using axon::math::supported;
using axon::math::validate;
using i64 = std::int64_t;
constexpr Kernel invalid = static_cast<Kernel>(99);
constexpr std::array kernels{Kernel::baseline, Kernel::avx2, Kernel::neon, Kernel::mask, invalid};
constexpr i64 guard = -42;
static_assert(noexcept(validate(nullptr, nullptr, 0, nullptr, 0)));
static_assert(noexcept(path(Kernel::mask, 40)));

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void capabilities() {
    check(supported(Kernel::baseline), "baseline unavailable");
    check(supported(Kernel::mask), "portable mask unavailable");
    check(!supported(invalid), "unknown kernel available");
    check(supported(preferred()), "default kernel unavailable");
    check(preferred() == (supported(Kernel::avx2) ? Kernel::avx2 : Kernel::baseline),
          "C ABI default changed");
    std::uint32_t built = AXON_MATH_KERNEL_BASELINE | AXON_MATH_KERNEL_MASK;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    built |= AXON_MATH_KERNEL_AVX2;
    check(supported(Kernel::avx2) == bool(__builtin_cpu_supports("avx2")), "AVX2 mismatch");
#else
    check(!supported(Kernel::avx2), "unexpected AVX2");
#endif
#if defined(__linux__) && defined(__aarch64__) && defined(__ARM_NEON)
    built |= AXON_MATH_KERNEL_NEON;
    check(supported(Kernel::neon) == bool(getauxval(AT_HWCAP) & HWCAP_ASIMD), "ASIMD mismatch");
#elif defined(__linux__) && defined(__arm__) && (defined(__ARM_NEON) || \
    (defined(__ARM_PCS_VFP) && __ARM_ARCH >= 7 && defined(__GNUC__) && !defined(__clang__)))
    built |= AXON_MATH_KERNEL_NEON;
    check(supported(Kernel::neon) == bool(getauxval(AT_HWCAP) & HWCAP_NEON), "NEON mismatch");
#else
    check(!supported(Kernel::neon), "unexpected NEON");
#endif
    check(axon_math_build_id_v1() && *axon_math_build_id_v1(), "empty math build ID");
    check(axon_math_kernels_v1(0) == built, "compiled kernel mask mismatch");
    check(axon_math_kernels_v1(2) == 0, "unknown kernel query accepted");
    std::uint32_t executable = 0;
    for (auto kernel : kernels) {
        if (supported(kernel)) executable |= 1u << static_cast<unsigned>(kernel);
    }
    check(axon_math_kernels_v1(1) == executable, "executable kernel mask mismatch");
    check((executable & ~built) == 0, "uncompiled kernel advertised");
}

void dispatch() {
    using namespace std::literals;
    for (auto stride : {0u, 1u, 8u, 16u, 24u, 40u, 41u, 48u}) {
        const bool valid = stride && stride % sizeof(i64) == 0;
        for (auto kernel : kernels) {
            auto expected = "invalid"sv;
            if (valid && supported(kernel)) {
                if (stride == 8) {
                    expected = kernel == Kernel::avx2 ? "avx2"sv :
                               kernel == Kernel::neon ? "neon"sv : "baseline"sv;
                } else {
                    expected = kernel == Kernel::mask && stride == 40 ? "mask"sv : "strided"sv;
                }
            }
            check(path(kernel, stride) == expected, "wrong dispatch path");
        }
        check(std::string_view(axon_math_path_v1(stride)) == path(preferred(), stride),
              "C ABI path mismatch");
    }
}

void preflight() {
    std::array<i64, 20> input{};
    std::array<i64, 4> out{guard, guard, guard, guard};
    const auto before = out;
    axon_i64_view_v1 view{sizeof(view), 1, input.data(), sizeof(input), 2, 2, 80, 40};
    check(validate(&view, nullptr, 0, out.data(), 4) == AXON_OK, "valid preflight rejected");
    check(validate(nullptr, nullptr, 0, out.data(), 4) == AXON_BAD_ABI, "null view accepted");
    check(validate(&view, nullptr, 0, input.data() + 1, 4) == AXON_ALIAS,
          "output in strided input padding accepted");
    check(validate(&view, out.data(), 2, out.data(), 4) == AXON_ALIAS, "seed alias accepted");
    view.extent_bytes = 127;
    check(validate(&view, nullptr, 0, out.data(), 4) == AXON_BAD_LAYOUT, "short view accepted");
    view.rows = std::numeric_limits<std::uint64_t>::max();
    check(validate(&view, nullptr, 0, out.data(), 4) == AXON_OVERFLOW, "overflow accepted");
    check(out == before, "preflight wrote output");
}

void compare(std::size_t rows, std::size_t cols, std::size_t step) {
    constexpr std::array<i64, 11> values{
        0, std::numeric_limits<i64>::min(), 1, -1, std::numeric_limits<i64>::max(),
        0, i64{1} << 32, -(i64{1} << 32), 2, 0, 0};
    const auto pitch = cols * step + 3;
    const auto extent = (rows - 1) * pitch + (cols - 1) * step + 1;
    // Offset the inputs and leave no padding after the final scalar tail.
    std::vector<i64> input(extent + 1, guard), seed(cols + 1);
    for (std::size_t c = 0; c < cols; ++c) {
        seed[c + 1] = values[(c + 4) % values.size()];
        for (std::size_t r = 0; r < rows; ++r)
            input[1 + r * pitch + c * step] = values[(r * 5 + c) % values.size()];
    }
    const auto original = input, initial = seed;
    const axon_i64_view_v1 view{sizeof(view), 1, input.data() + 1, extent * sizeof(i64),
                                rows, cols, pitch * sizeof(i64), step * sizeof(i64)};
    const auto count = rows * cols;
    const std::vector<i64> untouched(count + 2, guard);
    for (auto prior : std::array<const i64*, 3>{nullptr, seed.data() + 1, view.data}) {
        const auto n = prior ? cols : 0;
        auto reference = untouched;
        check(validate(&view, prior, n, reference.data() + 1, count) == AXON_OK &&
              reference == untouched, "preflight failed");
        check(fill_forward(Kernel::baseline, &view, prior, n, reference.data() + 1, count) ==
              AXON_OK, "baseline rejected input");
        check(reference.front() == guard && reference.back() == guard, "guard overwritten");
        auto automatic = untouched;
        check(axon_math_fill_forward_positive_i64_v1(&view, prior, n, automatic.data() + 1,
              count) == AXON_OK && automatic == reference, "C ABI mismatch");
        for (auto kernel : kernels) {
            auto output = untouched;
            auto* dst = output.data() + 1;
            const bool available = supported(kernel);
            check(fill_forward(kernel, &view, prior, n, dst, count - 1) ==
                  (available ? AXON_BAD_LAYOUT : AXON_INTERNAL), "invalid count accepted");
            check(output == untouched, "write on invalid count");
            const auto code = fill_forward(kernel, &view, prior, n, dst, count);
            check(code == (available ? AXON_OK : AXON_INTERNAL), "wrong status");
            check(output == (available ? reference : untouched), "wrong output or guard");
        }
        check(input == original && seed == initial, "source changed");
    }
}
}  // namespace

int main() {
    capabilities();
    dispatch();
    preflight();
    // Seed alone, seed + tail, a complete row pair and both parities of
    // longer scans. Vary the widths on either side of vector boundaries.
    for (std::size_t rows : {1, 2, 3, 4, 9, 32})
        for (std::size_t cols : {1, 2, 3, 4, 5, 7, 8, 9, 17, 257})
            for (std::size_t step : {1, 3, 5, 6})
                compare(rows, cols, step);
    std::cout << "PASS kernel parity, invalid requests and unavailable paths"
              << " avx2=" << supported(Kernel::avx2)
              << " neon=" << supported(Kernel::neon) << '\n';
}
