#pragma once

#include "../net/types.hpp"
#include "../numeric.hpp"

#include <atomic>
#include <concepts>
#include <cstdint>
#include <expected>
#include <functional>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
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

// A fixed acyclic path. Inputs are borrowed through compute, then the inbox
// takes ownership of the output. Each call holds its slot through the reply.
// A local handler that ignores cancellation can delay this synchronous call.
class NumericPipeline {
    NumericPlan plan_;
    NumericRequirements requirements_;
    unsigned max_in_flight_;
    mutable std::atomic<unsigned> active_{0};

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
    NumericPipeline(NumericPlan plan, unsigned max_in_flight)
        : plan_(std::move(plan)), requirements_(plan_.requirements()), max_in_flight_(max_in_flight) {
        if (plan_.options().inplace) throw std::invalid_argument("pipeline requires disjoint output");
        if (!max_in_flight_) throw std::invalid_argument("pipeline requires a positive request limit");
    }

    [[nodiscard]] std::size_t output_bytes() const noexcept { return requirements_.output_bytes; }
    [[nodiscard]] unsigned max_in_flight() const noexcept { return max_in_flight_; }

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
        if (numeric_status) numeric_status->reset();
        if (plan_.options().precision != 8 * sizeof(T) || a.size() != requirements_.a_count ||
            b.size() != requirements_.b_count || overlap(a, b)) return reject(status::invalid);
        return dispatch(peer, ctx, a, b, numeric_status);
    }

    template<math::Real T, class Endpoint>
    [[nodiscard]] result<bulk::Receipt> execute(Endpoint& peer, context ctx,
            math::MatrixView<T> a, math::MatrixView<T> b, std::optional<int>* numeric_status = nullptr) const {
        if (numeric_status) numeric_status->reset();
        if (!plan_.matches_layout(a, b) || a.data.size() < requirements_.a_count ||
            b.data.size() < requirements_.b_count) return reject(status::invalid);
        return dispatch(peer, ctx, a.data, b.data, numeric_status);
    }

    template<math::Real T, class Endpoint>
    [[nodiscard]] result<bulk::Receipt> execute(Endpoint& peer, context ctx,
            math::MatrixView<T> a, std::type_identity_t<std::span<const T>> x,
            std::optional<int>* numeric_status = nullptr) const {
        return execute(peer, ctx, a, math::MatrixView<T>{x, x.size(), 1}, numeric_status);
    }

private:
    template<math::Real T, class Endpoint>
    [[nodiscard]] result<bulk::Receipt> dispatch(Endpoint& peer, context ctx,
            std::span<const T> a, std::span<const T> b, std::optional<int>* numeric_status) const {
        if (peer.on_worker_thread()) return reject(status::invalid);
        unsigned n = active_.load(std::memory_order_relaxed);
        do {
            if (n >= max_in_flight_) return reject(status::busy);
        } while (!active_.compare_exchange_weak(n, n + 1, std::memory_order_relaxed));
        struct Release {
            std::atomic<unsigned>& active;
            ~Release() { active.fetch_sub(1, std::memory_order_relaxed); }
        } release{active_};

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
        auto pending = peer.ask(ctx, std::move(*frame));
        if (!pending) return std::unexpected(pending.error());
        return pending->get();
    }
};
}  // namespace axon::task
