#include <axon/math/kernel.hpp>

#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using axon::math::Kernel;
using i64 = std::int64_t;

bool number(std::string_view text, std::size_t& result) {
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, result);
    return parsed.ec == std::errc{} && parsed.ptr == end && result > 0;
}
}  // namespace

// Omit repeats for a single, untimed call that can be traced in an emulator.
// Keep generation and the independent reference outside the math library.
int main(int argc, char** argv) {
    std::size_t rows{}, cols{}, repeats = 1;
    if ((argc != 4 && argc != 5) ||
        (std::string_view(argv[1]) != "baseline" && std::string_view(argv[1]) != "neon") ||
        !number(argv[2], rows) || !number(argv[3], cols) ||
        (argc == 5 && !number(argv[4], repeats)) || cols > 4096 || rows > 4096 ||
        rows * cols > 4 * 1024 * 1024) {
        std::cerr << "usage: arm_math_bench baseline|neon rows cols [repeats]\n";
        return 2;
    }
    const auto kernel = std::string_view(argv[1]) == "neon" ? Kernel::neon : Kernel::baseline;
    const auto pitch = cols + 3;
    std::vector<i64> data(rows * pitch), seed(cols), output(rows * cols);
    for (std::size_t c = 0; c < cols; ++c)
        seed[c] = static_cast<i64>(c % 91) - 7;
    for (std::size_t t = 0; t < rows; ++t)
        for (std::size_t c = 0; c < cols; ++c)
            data[t * pitch + c] = static_cast<i64>((t * 43 + c * 79) % 113) - 81;
    const axon_i64_view_v1 view{sizeof(view), 1, data.data(), data.size() * sizeof(i64),
                                rows, cols, pitch * sizeof(i64), sizeof(i64)};
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    for (std::size_t i = 0; i < repeats; ++i) {
        const auto result = axon::math::fill_forward(
            kernel, &view, seed.data(), cols, output.data(), output.size());
        if (result != AXON_OK) {
            if (axon::math::supported(kernel)) return 1;
            std::cerr << "unsupported kernel\n";
            return 77;
        }
    }
    const auto elapsed = clock::now() - start;
    std::uint64_t sum = 0;
    for (std::size_t c = 0; c < cols; ++c) {
        i64 carry = seed[c] > 0 ? seed[c] : 0;
        for (std::size_t t = 0; t < rows; ++t) {
            if (data[t * pitch + c] > 0) carry = data[t * pitch + c];
            if (output[t * cols + c] != carry) return 1;
            sum += carry;
        }
    }
    std::cout << argv[1] << " rows=" << rows << " cols=" << cols << " sum=" << sum;
    if (argc == 5)
        std::cout << " repeats=" << repeats << " elapsed_ns="
                  << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    std::cout << '\n';
}
