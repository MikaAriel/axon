#pragma once

#include "in_flight.hpp"
#include "../memory/budget.hpp"
#include "../net/types.hpp"
#include "../numeric.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <expected>
#include <functional>
#include <future>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace axon::task {

// Run a synchronous producer against the endpoint's final storage. It must
// report the number of initialized bytes, or a status on failure. No caller
// sees a partially filled or cancelled frame.
template<class Endpoint, class Fill>
[[nodiscard]] std::expected<bulk::Frame, status> prepare_checked(
        Endpoint& peer, context ctx, std::size_t size, Fill&& fill) {
    if (ctx.stop.stop_requested()) return std::unexpected(status::cancelled);
    if (clock::now() >= ctx.deadline) return std::unexpected(status::expired);
    std::expected<std::size_t, status> count = std::unexpected(status::internal);
    auto checked = [&](std::span<std::byte> dst) {
        if (dst.size() == size) count = std::invoke(fill, dst);
    };
    auto frame = peer.try_prepare(size, std::ref(checked));
    if (!frame) return frame;
    if (!count) return std::unexpected(count.error());
    if (*count != size) return std::unexpected(status::invalid);
    if (ctx.stop.stop_requested()) return std::unexpected(status::cancelled);
    if (clock::now() >= ctx.deadline) return std::unexpected(status::expired);
    return frame;
}

// Single-owner observation of an already submitted request. A wait deadline
// or cancellation only stops this wait. The original request context still
// governs dispatch. A valid handle after a wait can be polled again.
class PipelineCompletion {
    friend class NumericPipeline;
    template<math::Real T> friend class NumericWorker;
    bulk::Pending pending_;
    explicit PipelineCompletion(bulk::Pending pending) noexcept : pending_(std::move(pending)) {}

    static std::unexpected<failure> unresolved(status reason) {
        return std::unexpected(failure{reason, delivery::uncertain});
    }
public:
    PipelineCompletion() noexcept = default;
    PipelineCompletion(const PipelineCompletion&) = delete;
    PipelineCompletion& operator=(const PipelineCompletion&) = delete;
    PipelineCompletion(PipelineCompletion&&) noexcept = default;
    PipelineCompletion& operator=(PipelineCompletion&&) noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return pending_.valid(); }
    [[nodiscard]] bool ready() const {
        return valid() && pending_.wait_for(clock::duration::zero()) == std::future_status::ready;
    }
    // get() waits without a bound. Only consuming the worker's final result
    // invalidates the handle. A busy/uncertain poll does not consume it.
    [[nodiscard]] result<bulk::Receipt> get() {
        if (!valid()) return unresolved(status::invalid);
        try { return pending_.get(); }
        catch (const std::future_error&) { return unresolved(status::internal); }
    }
    [[nodiscard]] result<bulk::Receipt> try_get() {
        if (!valid()) return unresolved(status::invalid);
        if (!ready()) return unresolved(status::busy);
        return get();
    }
    [[nodiscard]] result<bulk::Receipt> wait_until(clock::time_point deadline) {
        if (!valid()) return unresolved(status::invalid);
        if (pending_.wait_until(deadline) != std::future_status::ready)
            return unresolved(status::expired);
        return get();
    }
    [[nodiscard]] result<bulk::Receipt> wait(context ctx) {
        if (!ctx.stop.stop_possible()) return wait_until(ctx.deadline);
        if (!valid()) return unresolved(status::invalid);
        // A future has no stop-token wait. Limit the polling interval only
        // for callers requesting cancellation, always honoring their deadline.
        while (!ready()) {
            if (ctx.stop.stop_requested()) return unresolved(status::cancelled);
            const auto now = clock::now();
            if (now >= ctx.deadline) return unresolved(status::expired);
            pending_.wait_until(std::min(ctx.deadline, now + std::chrono::milliseconds(1)));
        }
        return get();
    }
};

// Inputs are borrowed through compute. After acceptance the inbox owns the
// output until dispatch completes, independently of the future's lifetime.
class NumericPipeline {
    NumericPlan plan_;
    NumericRequirements requirements_;
    unsigned max_in_flight_;
    std::shared_ptr<std::atomic<unsigned>> active_;

    static std::unexpected<failure> reject(status why) {
        return std::unexpected(failure{why, delivery::not_sent});
    }
    template<class T>
    static bool overlap(std::span<const T> a, std::span<const T> b) noexcept {
        if (b.empty()) return false;
        const auto x = reinterpret_cast<std::uintptr_t>(a.data());
        const auto y = reinterpret_cast<std::uintptr_t>(b.data());
        return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
    }

public:
    // The legacy default follows the plan's descriptor count. A different
    // in-flight bound also covers requests that have already finished compute.
    explicit NumericPipeline(NumericPlan plan) : NumericPipeline(plan, plan.options().slots) {}
    NumericPipeline(NumericPlan plan, unsigned max_in_flight,
                    const std::shared_ptr<memory::MemoryBudget>& budget = {})
        : plan_(std::move(plan)), requirements_(plan_.requirements()), max_in_flight_(max_in_flight) {
        if (plan_.options().inplace) throw std::invalid_argument("pipeline requires disjoint output");
        if (!max_in_flight_) throw std::invalid_argument("pipeline requires a positive request limit");
        active_ = std::allocate_shared<std::atomic<unsigned>>(
            memory::BudgetAllocator<std::atomic<unsigned>>{budget}, 0u);
    }
    NumericPipeline(const NumericPipeline&) = delete;
    NumericPipeline& operator=(const NumericPipeline&) = delete;

    [[nodiscard]] std::size_t output_bytes() const noexcept { return requirements_.output_bytes; }
    [[nodiscard]] unsigned max_in_flight() const noexcept { return max_in_flight_; }
    [[nodiscard]] unsigned in_flight() const noexcept { return active_->load(std::memory_order_acquire); }

    // Compute into final frame storage synchronously. Return once the endpoint
    // accepts the request, without waiting for its worker or allocating a waiter.
    template<math::Real T, class Endpoint>
    [[nodiscard]] result<PipelineCompletion> submit(Endpoint& peer, context ctx,
            std::span<const T> a, std::span<const T> b = {},
            std::optional<int>* numeric_status = nullptr) const {
        return spans<true>(peer, ctx, a, b, numeric_status);
    }
    template<math::Real T, class Endpoint>
    [[nodiscard]] result<PipelineCompletion> submit(Endpoint& peer, context ctx,
            math::MatrixView<T> a, math::MatrixView<T> b, std::optional<int>* numeric_status = nullptr) const {
        return views<true>(peer, ctx, a, b, numeric_status);
    }
    template<math::Real T, class Endpoint>
    [[nodiscard]] result<PipelineCompletion> submit(Endpoint& peer, context ctx,
            math::MatrixView<T> a, std::type_identity_t<std::span<const T>> x,
            std::optional<int>* numeric_status = nullptr) const {
        return submit(peer, ctx, a, math::MatrixView<T>{x, x.size(), 1}, numeric_status);
    }

    // Keep the original strict span contract. Matrix views explicitly describe
    // the readable elements, allowing shared inputs and trailing row padding.
    template<math::Real T, class Endpoint>
    [[nodiscard]] result<bulk::Receipt> execute(Endpoint& peer, context ctx,
            std::span<const T> a, std::span<const T> b = {}) const {
        return execute<T>(peer, ctx, a, b, nullptr);
    }
    // Optional per-call detail. Empty when no math call could run, AXON_OK
    // on compute success, or the original numeric error on compute failure.
    template<math::Real T, class Endpoint>
    [[nodiscard]] result<bulk::Receipt> execute(Endpoint& peer, context ctx,
            std::span<const T> a, std::span<const T> b, std::optional<int>* numeric_status) const {
        return spans<false>(peer, ctx, a, b, numeric_status);
    }

    template<math::Real T, class Endpoint>
    [[nodiscard]] result<bulk::Receipt> execute(Endpoint& peer, context ctx,
            math::MatrixView<T> a, math::MatrixView<T> b, std::optional<int>* numeric_status = nullptr) const {
        return views<false>(peer, ctx, a, b, numeric_status);
    }

    template<math::Real T, class Endpoint>
    [[nodiscard]] result<bulk::Receipt> execute(Endpoint& peer, context ctx,
            math::MatrixView<T> a, std::type_identity_t<std::span<const T>> x,
            std::optional<int>* numeric_status = nullptr) const {
        return execute(peer, ctx, a, math::MatrixView<T>{x, x.size(), 1}, numeric_status);
    }

private:
    template<bool Async>
    using Reply = result<std::conditional_t<Async, PipelineCompletion, bulk::Receipt>>;
    template<bool Async, math::Real T, class Endpoint>
    [[nodiscard]] Reply<Async> spans(Endpoint& peer, context ctx,
            std::span<const T> a, std::span<const T> b, std::optional<int>* numeric_status) const {
        if (numeric_status) numeric_status->reset();
        if (plan_.options().precision != 8 * sizeof(T) || a.size() != requirements_.a_count ||
            b.size() != requirements_.b_count || overlap(a, b)) return reject(status::invalid);
        return dispatch<Async>(peer, ctx, a, b, numeric_status);
    }
    template<bool Async, math::Real T, class Endpoint>
    [[nodiscard]] Reply<Async> views(Endpoint& peer, context ctx,
            math::MatrixView<T> a, math::MatrixView<T> b, std::optional<int>* numeric_status) const {
        if (numeric_status) numeric_status->reset();
        if (!plan_.matches_layout(a, b) || a.data.size() < requirements_.a_count ||
            b.data.size() < requirements_.b_count) return reject(status::invalid);
        return dispatch<Async>(peer, ctx, a.data, b.data, numeric_status);
    }
    template<bool Async, math::Real T, class Endpoint>
    [[nodiscard]] Reply<Async> dispatch(Endpoint& peer, context ctx,
            std::span<const T> a, std::span<const T> b, std::optional<int>* numeric_status) const {
        if (peer.on_worker_thread()) return reject(status::invalid);
        unsigned n = active_->load(std::memory_order_relaxed);
        do {
            if (n >= max_in_flight_) return reject(status::busy);
        } while (!active_->compare_exchange_weak(n, n + 1, std::memory_order_relaxed));
        detail::InFlight lease(active_);

        const auto run = [&](std::span<std::byte> dst) -> std::expected<std::size_t, status> {
            if (reinterpret_cast<std::uintptr_t>(dst.data()) % alignof(T))
                return std::unexpected(status::invalid);
            auto* output = ::new (static_cast<void*>(dst.data())) T[requirements_.output_count];
            const auto code = plan_.try_execute(a.data(), a.size(), b.empty() ? nullptr : b.data(),
                                                b.size(), output, requirements_.output_count);
            if (numeric_status) *numeric_status = code;
            if (!code) return std::unexpected(status::busy);
            if (code == AXON_OK) return dst.size();
            return std::unexpected(code == AXON_INTERNAL ? status::internal : status::invalid);
        };
        auto frame = prepare_checked(peer, ctx, output_bytes(), run);
        if (!frame) return reject(frame.error());
        if constexpr (Async) {
            auto pending = peer.ask_tracked(ctx, std::move(*frame), std::move(lease));
            if (!pending) return std::unexpected(pending.error());
            return PipelineCompletion(std::move(*pending));
        } else {
            // Keep compatibility with synchronous endpoints implementing ask().
            auto pending = peer.ask(ctx, std::move(*frame));
            if (!pending) return std::unexpected(pending.error());
            return pending->get();
        }
    }
};
}  // namespace axon::task
