#pragma once

#include <atomic>
#include <memory>
#include <utility>

namespace axon::task {
class NumericPipeline;

namespace detail {
// The worker owns this lease once a request has been accepted. Neither
// discarding a future nor destroying its pipeline cancels the request.
class InFlight {
    friend class axon::task::NumericPipeline;
    std::shared_ptr<std::atomic<unsigned>> count_;
    explicit InFlight(const std::shared_ptr<std::atomic<unsigned>>& count) noexcept : count_(count) {}
public:
    InFlight() noexcept = default;
    InFlight(const InFlight&) = delete;
    InFlight& operator=(const InFlight&) = delete;
    InFlight(InFlight&&) noexcept = default;
    InFlight& operator=(InFlight&& other) noexcept {
        if (this != &other) {
            release();
            count_ = std::move(other.count_);
        }
        return *this;
    }
    ~InFlight() { release(); }
    void release() noexcept {
        if (count_) {
            count_->fetch_sub(1, std::memory_order_release);
            count_.reset();
        }
    }
};
} // namespace detail
} // namespace axon::task
