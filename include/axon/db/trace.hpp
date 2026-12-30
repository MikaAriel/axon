#pragma once

#include <array>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstddef>

// Opt-in, single-thread observations. No SQL, DSN, payload or pointer is recorded.
// Timers can nest: e.g. decode time is included in a direct read's query time.
namespace axon::db::trace {
using Clock = std::chrono::steady_clock;
enum class Stage : unsigned {
    pool_wait, connect, reset, prepare, query, decode, begin, commit, rollback,
    read, inference, record, consume, ack, count
};
struct Counter {
    std::uint64_t calls{}, ns{};
};
struct Sample {
    std::array<Counter, static_cast<std::size_t>(Stage::count)> counters{};
    std::uint64_t rows_submitted{}, pipeline_syncs{};
    Counter& operator[](Stage stage) noexcept { return counters[static_cast<unsigned>(stage)]; }
    const Counter& operator[](Stage stage) const noexcept { return counters[static_cast<unsigned>(stage)]; }
};
namespace detail {
inline thread_local Sample* current{};
inline thread_local Clock::time_point limit = Clock::time_point::max();
} // namespace detail

class Scope {
    Sample* previous_ = detail::current;
    Clock::time_point limit_ = detail::limit;

public:
    explicit Scope(Sample& sample, Clock::time_point deadline = Clock::time_point::max()) noexcept {
        detail::current = &sample;
        if (deadline < limit_) detail::limit = deadline;
    }
    ~Scope() {
        detail::current = previous_;
        detail::limit = limit_;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

class Timer {
    Counter* counter_;
    Clock::time_point start_;

public:
    explicit Timer(Stage stage) noexcept
        : counter_(detail::current ? &(*detail::current)[stage] : nullptr),
          start_(counter_ ? Clock::now() : Clock::time_point{}) {}
    ~Timer() {
        if (counter_) {
            ++counter_->calls;
            counter_->ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start_).count();
        }
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
};

inline Clock::time_point deadline() noexcept { return detail::limit; }
// Only applies to deadline-aware operations. Never interpret it as a guarantee
// for blocking connection startup, transaction completion, or other drivers.
inline int poll_timeout_ms() noexcept {
    const auto end = deadline();
    if (end == Clock::time_point::max()) return -1;
    const auto now = Clock::now();
    if (end <= now) return 0;
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(end - now).count();
    return left > INT_MAX ? INT_MAX : static_cast<int>(left);
}
} // namespace axon::db::trace
