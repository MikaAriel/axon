#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace axon {

enum class Bottleneck { unknown, queue, db, transfer, compute, inference };

constexpr std::string_view bottleneck_name(Bottleneck value) noexcept {
    switch (value) {
    case Bottleneck::queue: return "queue";
    case Bottleneck::db: return "db";
    case Bottleneck::transfer: return "transfer";
    case Bottleneck::compute: return "compute";
    case Bottleneck::inference: return "inference";
    default: return "unknown";
    }
}

struct GuardOptions {
    std::uint64_t target_ns{}; // p99 target. Zero monitors only explicit adverse outcomes.
    unsigned window{32}, cooldown_windows{1};
    unsigned background_credits{8}, min_background_credits{};
};

// One terminal observation per offered request. Supply disjoint component
// intervals only. Never sum a nested timer with its enclosing interval.
struct GuardObservation {
    std::uint64_t elapsed_ns{}, queue_ns{}, db_ns{}, transfer_ns{}, compute_ns{};
    std::uint64_t inference_ns{}; // composite when DMA / kernel / worker times are inseparable
    bool missed{}, rejected{}, failed{};
};

struct GuardSnapshot {
    std::uint64_t observed{}, misses{}, rejections{}, failures{}, windows{};
    // Last complete window. p99 excludes failed and rejected requests and
    // is unavailable if consumed_in_window is zero. Include late deliveries.
    unsigned consumed_in_window{}, unhealthy_in_window{};
    std::uint64_t p99_ns{}, max_ns{};
    Bottleneck bottleneck{}; // largest component of the p99 request
    unsigned background_credits{}, remaining_credits{};
    bool retune_requested{};
};

// Single producer. All methods after setup are bounded, do not allocate and
// never change the foreground route. Only optional work calls try_background().
class PerformanceGuard {
    struct Point {
        std::uint64_t ns{};
        Bottleneck cause{};
    };
    static constexpr unsigned max_window = 1024;
    GuardOptions options_;
    GuardSnapshot state_{};
    std::array<Point, 1 + max_window / 100> tail_{};
    unsigned seen_{}, consumed_{}, unhealthy_{}, over_{}, under_{}, cooldown_{};

    static Bottleneck largest(GuardObservation s) noexcept {
        auto remainder = s.elapsed_ns;
        Point best;
        for (auto part : {Point{s.queue_ns, Bottleneck::queue}, Point{s.db_ns, Bottleneck::db},
                          Point{s.transfer_ns, Bottleneck::transfer}, Point{s.compute_ns, Bottleneck::compute},
                          Point{s.inference_ns, Bottleneck::inference}}) {
            if (part.ns > remainder) return Bottleneck::unknown;
            remainder -= part.ns;
            if (part.ns > best.ns) best = part;
            else if (part.ns == best.ns) best.cause = Bottleneck::unknown;
        }
        return best.ns > remainder ? best.cause : Bottleneck::unknown;
    }

    // Nearest-rank p99 is element floor(n / 100) in descending order.
    // Track at most 11 points, even with a mix of rejections and completions.
    void add_sample(GuardObservation s) noexcept {
        Point point{s.elapsed_ns, largest(s)};
        for (unsigned i = 0; i <= options_.window / 100; ++i) {
            if (i == consumed_) {
                tail_[i] = point;
                break;
            }
            if (point.ns > tail_[i].ns) std::swap(point, tail_[i]);
        }
        ++consumed_;
    }

    void adjust() noexcept {
        if (cooldown_) {
            --cooldown_;
            return;
        }
        const auto target = options_.target_ns;
        const bool bad = unhealthy_ || (target && state_.p99_ns > target);
        // Strictly below 90%, without multiplying large timestamps.
        const bool headroom = !target || state_.p99_ns < target - target / 10;
        over_ = bad ? over_ + 1 : 0;
        under_ = !bad && headroom ? under_ + 1 : 0;
        if (over_ < 2 && under_ < 2) return;

        auto& credits = state_.background_credits;
        const auto before = credits;
        if (over_) {
            state_.retune_requested = true;
            credits = std::max(options_.min_background_credits, credits / 2);
        } else if (credits < options_.background_credits) {
            ++credits;
        }
        if (credits != before) cooldown_ = options_.cooldown_windows;
        over_ = under_ = 0;
    }

public:
    explicit PerformanceGuard(GuardOptions options = {}) : options_(options) {
        if (options.window < 2 || options.window > max_window ||
            options.min_background_credits > options.background_credits)
            throw std::invalid_argument("guard needs a 2..1024 request window and a valid credit floor");
        state_.remaining_credits = state_.background_credits = options.background_credits;
    }

    void observe(GuardObservation sample) noexcept {
        ++state_.observed;
        state_.misses += sample.missed;
        state_.rejections += sample.rejected;
        state_.failures += sample.failed;
        unhealthy_ += sample.missed || sample.rejected || sample.failed;
        if (!sample.rejected && !sample.failed) add_sample(sample);
        if (++seen_ < options_.window) return;

        ++state_.windows;
        state_.consumed_in_window = consumed_;
        state_.unhealthy_in_window = unhealthy_;
        const Point p99 = consumed_ ? tail_[consumed_ / 100] : Point{};
        state_.p99_ns = p99.ns;
        state_.max_ns = consumed_ ? tail_[0].ns : 0;
        state_.bottleneck = p99.cause;
        adjust();
        state_.remaining_credits = state_.background_credits;
        seen_ = consumed_ = unhealthy_ = 0;
    }

    [[nodiscard]] GuardSnapshot snapshot() const noexcept { return state_; }

    // One credit per caller-defined unit of optional work. No carry-over.
    [[nodiscard]] bool try_background() noexcept {
        if (!state_.remaining_credits) return false;
        --state_.remaining_credits;
        return true;
    }

    // The owner handles revalidation away from the request path.
    void acknowledge_retune() noexcept { state_.retune_requested = false; }
};

} // namespace axon
