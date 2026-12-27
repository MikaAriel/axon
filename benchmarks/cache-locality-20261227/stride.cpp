// Standalone experiment for the AXON tree containing this file. No perf events.
// Only the physical row stride of B changes. A, B and C never alias.
#include "numeric_kernel.hpp"
#include "numeric_validation.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#include <random>
#include <sched.h>
#include <stdexcept>

namespace {
using namespace axon::detail;
constexpr int side = 128, calls = 16, rounds = 36;
struct Case { int stride; bool copy; };

template<class T>
void measure(bool wide) {
    constexpr int line = 64 / sizeof(T);
    alignas(4096) static T a[side * side], src[side * side], c[side * side];
    alignas(4096) static T store[side * 256 + 8 * line];
    static int ref[side * side];
    std::mt19937 gen(742);
    for (int i = 0; i < side * side; ++i) {
        a[i] = int(gen() % 7) - 3;
        src[i] = int(gen() % 7) - 3;
    }
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j) {
            int sum = 0;
            for (int p = 0; p < side; ++p)
                sum += int(a[i*side+p]) * int(src[p*side+j]);
            ref[i*side+j] = sum;
        }
    axon_numeric_options opt{};
    opt.struct_size = sizeof(opt);
    opt.abi_version = 1;
    opt.op = AXON_NUMERIC_MATMUL;
    opt.precision = sizeof(T)*8;
    opt.m = opt.n = opt.k = opt.lda = side;
    opt.ldb = side;
    if (wide && !avx512_kernel(opt, 8).run) return;
    std::array<Case, 8> cases{{{128,false}, {129,false}, {136,false}, {144,false},
                               {160,false}, {192,false}, {256,false}, {128+line,true}}};
    for (int round = 0; round < rounds; ++round) {
        const auto offset = std::array{0,1,7}[round % 3] * line;
        auto* b = store + offset;
        std::shuffle(cases.begin(), cases.end(), gen);
        int pos = 0;
        for (auto [stride, copy] : cases) {
            opt.ldb = stride;
            NumericKernel plan;
            if (wide) plan = avx512_kernel(opt, 8);
            else axon_bind_matmul_kernel_v1(opt, plan, sizeof(plan));
            if (!plan.run || validation::product<T>(side, side, side, a, side*side, side,
                b, side*stride, stride, c, side*side)) throw std::runtime_error("invalid binding");
            auto fill = [&] {
                for (int p = 0; p < side; ++p)
                    std::copy_n(src + p*side, side, b + p*stride);
            };
            std::fill_n(b, side*stride, std::numeric_limits<T>::quiet_NaN());
            fill();
            for (int i = 0; i < 4; ++i) plan.run(opt, nullptr, a, b, c);
            std::fill_n(c, side*side, std::numeric_limits<T>::quiet_NaN());
            const int cpu = sched_getcpu();
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < calls; ++i) {
                if (copy) fill();
                plan.run(opt, nullptr, a, b, c);
            }
            auto elapsed = std::chrono::steady_clock::now() - start;
            if (cpu < 0 || cpu != sched_getcpu() || !std::equal(c, c + side*side, ref))
                throw std::runtime_error("CPU changed or incorrect result");
            std::printf("%u,%s,%d,%d,%d,%d,%d,%d,%d,%lld,1\n",
                opt.precision, plan.name, round, pos++, cpu, offset*int(sizeof(T)),
                stride, int(copy), calls,
                static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()));
        }
    }
}
}
int main() {
    std::puts("bits,kernel,round,position,cpu,b_offset_bytes,ldb,copy,calls,total_ns,verified");
    measure<float>(false);
    measure<double>(false);
    measure<float>(true);
    measure<double>(true);
}
