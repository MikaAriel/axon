#include <axon/math.hpp>
#include <axon/memory.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <memory_resource>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace axon::math;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("numeric API test failed at line " + std::to_string(at.line()));
}

template<Real T>
void check_product() {
    std::array<T, 7> left{1, 2, 3, 99, 4, 5, 6};
    std::array<T, 6> right{1, 2, 3, 4, 5, 6};
    std::array<T, 4> out{};
    check(matmul<T>({left, 2, 3, 4}, {right, 3, 2}, out) == AXON_OK);
    const std::array<T, 4> expected{22, 28, 49, 64};
    check(out == expected);
    check(matmul<T>({left, 2, 3}, {right, 2, 2}, out) == AXON_BAD_LAYOUT);
    check(matmul<T>({left, 2, 3, 4}, {right, 3, 2}, std::span(out).first(3)) == AXON_BAD_LAYOUT);
    check(out == expected);
    check(std::string_view(matmul_path<T>(2, 2, 3)) != "invalid");
}

template<Real T>
void check_plan() {
    constexpr std::size_t n = 256;
    constexpr std::size_t bytes = n * sizeof(T);
    axon::memory::Pool pool{{bytes, 1, 1}};
    {
        axon::memory::Arena arena(std::move(pool.try_acquire(bytes).value()));
        std::pmr::vector<T> table(n, arena.resource());
        check(!pool.try_acquire(bytes));
        std::ranges::fill(table, T(77));
        check(!FftPlan<T>::prepare(std::span<T>{}));
        check(!FftPlan<T>::prepare(std::span(table).first(n - 1)));
        check(!FftPlan<T>::prepare(table, static_cast<NumericKernel>(999)));
        check(std::ranges::all_of(table, [](T x) { return x == 77; }));
        auto plan = FftPlan<T>::prepare(table);
        check(plan && plan->size() == n && plan->workspace_bytes() == bytes);
        check(std::string_view(plan->path()) != "invalid");
        const std::vector<T> snapshot(table.begin(), table.end());
        std::array<T, n> signal{}, reconstructed{};
        std::array<std::complex<T>, n / 2 + 1> bins{};
        signal[0] = 1;
        check(plan->bins() == bins.size() && std::string_view(plan->real_path()) != "invalid");
        check(plan->rfft(signal, std::span(bins).first(n / 2)) == AXON_BAD_LAYOUT);
        check(plan->rfft(signal, bins) == AXON_OK);
        check(std::ranges::all_of(bins, [](auto x) { return x == std::complex<T>{1, 0}; }));
        check(plan->irfft(bins, std::span(reconstructed).first(n - 1)) == AXON_BAD_LAYOUT);
        check(plan->irfft(bins, reconstructed) == AXON_OK && signal == reconstructed);
        auto round_trip = [&](std::size_t offset) {
            std::array<std::complex<T>, n> values{};
            values[offset] = {T(1), T(-2)};
            const auto original = values;
            check(plan->fft(std::span(values).first(n - 1)) == AXON_BAD_LAYOUT);
            check(values == original);
            for (unsigned i = 0; i < 16; ++i) {
                values = original;
                check(plan->fft(values) == AXON_OK);
                check(values[0] == original[offset]);
                check(plan->ifft(values) == AXON_OK);
                for (std::size_t j = 0; j < n; ++j)
                    check(std::abs(values[j] - original[j]) < 64 * std::numeric_limits<T>::epsilon());
            }
        };
        std::jthread worker(round_trip, 19);
        round_trip(11);
        worker.join();
        check(std::ranges::equal(snapshot, table));
    }
    check(pool.stats().in_use_blocks == 0 && pool.stats().growths == 0);
    check(pool.try_acquire(bytes).has_value());
}
}  // namespace

int main() {
    check_product<float>();
    check_product<double>();
    check_plan<float>();
    check_plan<double>();
    std::cout << "PASS numeric API, fixed arena and shared FFT plan\n";
}
