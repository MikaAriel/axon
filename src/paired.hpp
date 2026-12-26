#pragma once

#include <axon/benchmark.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace axon::benchmark::detail {

// A cooperative time limit for optional work. Nested plans inherit the
// outer deadline. No timing check in production kernel execution.
struct Timeout {};
class TrialWindow {
    using Clock = std::chrono::steady_clock;
    static inline thread_local TrialWindow* current{};
    TrialWindow* parent_{current};
    Clock::time_point start_ = Clock::now();
    std::uint64_t limit_;
public:
    explicit TrialWindow(std::uint64_t us) : limit_(us) { current = this; }
    TrialWindow(const TrialWindow&) = delete;
    ~TrialWindow() { current = parent_; }
    static bool expired() noexcept {
        for (auto* w = current; w; w = w->parent_) {
            if (w->limit_ && static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    Clock::now() - w->start_).count()) >= w->limit_) return true;
        }
        return false;
    }
    static void check() { if (expired()) throw Timeout{}; }
};

// sample(candidate, pair) returns elapsed ns for the entire batch. Pair zero
// is warmup. Alternate order and compare unrounded times for wins and ties.
inline Samples compare(std::size_t operations, auto sample) {
    if (!operations) throw std::invalid_argument("empty calibration batch");
    constexpr unsigned pairs = 20;
    std::array<std::uint64_t, pairs> base, candidate;
    unsigned wins = 0, ties = 0;
    TrialWindow::check();
    sample(false, 0);
    sample(true, 0);
    for (unsigned i = 0; i < pairs; ++i) {
        TrialWindow::check();
        const bool candidate_first = i % 2 != 0;
        auto& first = candidate_first ? candidate : base;
        auto& second = candidate_first ? base : candidate;
        first[i] = sample(candidate_first, i + 1);
        second[i] = sample(!candidate_first, i + 1);
        wins += candidate[i] < base[i];
        ties += candidate[i] == base[i];
    }
    TrialWindow::check();
    std::ranges::sort(base);
    std::ranges::sort(candidate);
    auto per_op = [operations](std::uint64_t ns) {
        return std::max<std::uint64_t>(1, (ns + operations / 2) / operations);
    };
    // Nearest-rank p95 is the 19th of 20 measured batches.
    return {per_op(std::midpoint(base[9], base[10])), per_op(base[18]),
            per_op(std::midpoint(candidate[9], candidate[10])), per_op(candidate[18]),
            wins, pairs, ties};
}

}  // namespace axon::benchmark::detail
