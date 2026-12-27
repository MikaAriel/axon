// Isolate the added work of the forward split and the public real FFT wrapper.
#include "numeric_kernel.hpp"
#include <axon/math.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>

int main() {
    alignas(64) float x[1024], table[1024], y[1026], reference[1026];
    std::minstd_rand gen(924);
    for (auto& v : x) v = (int(gen() % 2049) - 1024) / 1024.f;
    if (axon_math_fft_prepare_f32(1024, table, 1024)) return 1;
    axon_numeric_options real = AXON_NUMERIC_OPTIONS_INIT;
    real.op = AXON_NUMERIC_RFFT;
    real.n = 1024;
    real.precision = 32;
    auto inner = real;
    inner.n = 512;
    inner.op = AXON_NUMERIC_FFT;
    auto kernel = axon::detail::bind_numeric_kernel(real);
    if (!kernel.run || axon::detail::bind_numeric_kernel(inner).run != kernel.run) return 2;
    std::fprintf(stderr, "%s %s fused %d\n", kernel.name, kernel.permutation, kernel.fused);
    if (axon_math_rfft_f32(1024, table, 1024, x, 1024, reference, 1026, 0, 0)) return 3;

    using Clock = std::chrono::steady_clock;
    double times[120][3]{};
    for (int r = 0; r < 126; ++r) {
        for (int pos = 0; pos < 3; ++pos) {
            int path = (r + pos * (r % 2 + 1)) % 3;
            auto start = Clock::now();
            for (int j = 0; j < 512; ++j) {
                if (path == 2) {
                    if (axon_math_rfft_f32(1024, table, 1024, x, 1024, y, 1026, 0, 0)) return 4;
                } else {
                    kernel.run(path ? real : inner, table, x, nullptr, y);
                }
            }
            auto elapsed = Clock::now() - start;
            if (r >= 6) times[r - 6][path] = std::chrono::duration<double, std::nano>(elapsed).count() / 512.;
            if (path && !std::equal(reference, reference + 1026, y)) return 5;
        }
    }
    std::puts("inner_ns,bound_rfft_ns,public_rfft_ns,extra_for_split_ns,extra_for_api_ns");
    for (auto& row : times)
        std::printf("%.6f,%.6f,%.6f,%.6f,%.6f\n", row[0], row[1], row[2], row[1]-row[0], row[2]-row[1]);
}
