#include <axon/benchmark.hpp>
#include "../src/paired.hpp"

#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace {
void check(axon::benchmark::Samples s) {
    // No assumption about which implementation is faster on this machine.
    if (s.pairs != 20 || s.wins > s.pairs || s.ties > s.pairs - s.wins ||
        !s.base_median_ns || s.base_p95_ns < s.base_median_ns ||
        !s.candidate_median_ns || s.candidate_p95_ns < s.candidate_median_ns)
        throw std::runtime_error("invalid timing statistics");
}

void reject(auto operation) {
    try {
        (void)operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("accepted invalid calibration parameters");
}
}  // namespace

int main() {
    using namespace axon::benchmark;
    using axon::math::Kernel;
    unsigned calls = 0;
    const auto samples = detail::compare(2, [&](bool candidate, unsigned pair) {
        const bool candidate_first = pair && pair % 2 == 0;
        if (pair != calls / 2 || candidate != (calls % 2 ? !candidate_first : candidate_first))
            throw std::runtime_error("unbalanced calibration pair");
        ++calls;
        if (!pair) return 1000u; // warmup must not contribute a tie
        return candidate ? 20u : 2u * pair;
    });
    if (calls != 42 || samples != Samples{11, 19, 10, 10, 10, 20, 1})
        throw std::runtime_error("incorrect paired summary");
    reject([] { return detail::compare(0, [](bool, unsigned) { return 0u; }); });

    constexpr auto max = std::numeric_limits<std::size_t>::max();
    reject([] { return measure_math(Kernel::baseline, 0); });
    reject([] { return measure_math(Kernel::baseline, 4097); });
    reject([] { return measure_math(Kernel::baseline, max); });
    reject([] { return measure_math(static_cast<Kernel>(99), 64); });
    check(measure_math(Kernel::baseline, 1));
    check(measure_math(axon::math::preferred(), 4096));
    for (auto kernel : {Kernel::avx2, Kernel::neon}) {
        if (axon::math::supported(kernel))
            check(measure_math(kernel, 127));
        else
            reject([&] { return measure_math(kernel, 127); });
    }

    reject([] { return measure_frames(0, 1); });
    reject([] { return measure_frames(1, 0); });
    reject([] { return measure_frames(65537, 1); });
    reject([] { return measure_frames(1, 65); });
    reject([] { return measure_frames(max, max); });
    reject([] { return measure_frames(16644, 63); }); // fits before rounding only
    check(measure_frames(1, 64));
    check(measure_frames(1025, 7));
    check(measure_frames(65536, 16));
}
