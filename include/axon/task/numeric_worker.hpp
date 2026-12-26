#pragma once

#include "pipeline.hpp"
#include "../net/local.hpp"

#include <cstring>
#include <limits>

namespace axon::task {

// One prepared operation per worker. A submitted frame contains exactly
// requirements().a_count then b_count real scalars (including row padding).
// The callback runs on the worker and borrows the output only for its call.
// Caller-supplied FFT tables must outlive all accepted work.
template<math::Real T>
class NumericWorker {
public:
    using Callback = std::function<std::uint64_t(context, std::span<const T>)>;
private:
    struct Operation {
        NumericPlan plan;
        NumericRequirements req;
        Callback callback;
        memory::Buffer workspace;
        T* data;

        Operation(NumericPlan p, Callback f, memory::Buffer buffer)
            : plan(std::move(p)), req(plan.requirements()), callback(std::move(f)),
              workspace(std::move(buffer)),
              data(::new (workspace.bytes().data()) T[req.a_count + req.b_count + req.output_count]) {}

        result<std::uint64_t> run(context ctx, bulk::Bytes bytes) {
            // A frame may be sealed or contain only byte objects. Never cast
            // its contents to T*. Copy into live aligned scalars on this worker.
            std::memcpy(data, bytes.data(), bytes.size());
            auto* out = data + req.a_count + req.b_count;
            auto code = plan.try_execute(data, req.a_count, req.b_count ? data + req.a_count : nullptr,
                                         req.b_count, out, req.output_count);
            if (!code) return reject(status::busy);
            if (*code != AXON_OK) return reject(*code == AXON_INTERNAL ? status::internal : status::invalid);
            if (ctx.stop.stop_requested()) return reject(status::cancelled);
            if (clock::now() >= ctx.deadline) return reject(status::expired);
            return callback(ctx, {out, req.output_count});
        }
    };
    static std::unexpected<failure> reject(status why) {
        return std::unexpected(failure{why, delivery::not_sent});
    }
    static bulk::LocalPeer::TryHandler bind(NumericPlan plan, const bulk::Config& cfg, Callback callback) {
        bulk::local::validate(cfg);
        const auto req = plan.requirements();
        if (!callback || !cfg.managed_budget || !cfg.request_slots ||
            plan.options().precision != sizeof(T) * 8 || plan.options().inplace || req.execution_scratch_bytes)
            throw std::invalid_argument("worker needs a matching out-of-place plan, callback, budget and requests");
        constexpr auto mask = memory::block_alignment - 1;
        constexpr auto max = (std::numeric_limits<std::ptrdiff_t>::max() - mask) / sizeof(T);
        if (req.a_count > max || req.b_count > max - req.a_count ||
            req.output_count > max - req.a_count - req.b_count)
            throw std::length_error("numeric worker workspace overflow");
        const auto input = (req.a_count + req.b_count) * sizeof(T);
        if (input > cfg.max_bytes || (!cfg.frame_pool.empty() && cfg.frame_pool.back().bytes < input) ||
            std::ranges::any_of(cfg.frame_pool, [](const auto& c) { return c.initial != c.limit; }))
            throw std::invalid_argument("worker needs room for the input and fixed frame storage");
        // A LocalPeer serializes all invocations. One permanently leased
        // block suffices irrespective of the number of waiting requests.
        const auto bytes = input + req.output_bytes;
        memory::Pool pool({{(bytes + mask) & ~mask, 1, 1}}, cfg.managed_budget);
        if (cfg.realtime && cfg.realtime->lock_pools) pool.lock_pages();
        auto operation = std::allocate_shared<Operation>(memory::BudgetAllocator<Operation>{cfg.managed_budget},
            std::move(plan), std::move(callback), pool.try_acquire(bytes).value());
        return [op = std::move(operation)](context ctx, bulk::Bytes input) { return op->run(ctx, input); };
    }
    NumericRequirements req_;
    bool has_pool_;
    bulk::LocalPeer peer_;

public:
    NumericWorker(NumericPlan plan, const bulk::Config& cfg, Callback callback)
        : req_(plan.requirements()), has_pool_(!cfg.frame_pool.empty()),
          peer_(cfg, std::in_place_type<bulk::LocalPeer::TryHandler>,
                bind(std::move(plan), cfg, std::move(callback))) {}

    [[nodiscard]] std::size_t input_bytes() const noexcept { return (req_.a_count + req_.b_count) * sizeof(T); }
    [[nodiscard]] std::size_t output_bytes() const noexcept { return req_.output_bytes; }
    // Optional convenience for a configured input pool. External frames
    // can instead be submitted directly, including shared or sealed frames.
    [[nodiscard]] std::expected<bulk::Frame, status> try_prepare(
            std::span<const T> a, std::span<const T> b = {}) const {
        if (!has_pool_) return std::unexpected(status::unavailable);
        if (a.size() != req_.a_count || b.size() != req_.b_count) return std::unexpected(status::invalid);
        auto pack = [&](std::span<std::byte> dst) {
            std::memcpy(dst.data(), a.data(), a.size_bytes());
            if (!b.empty()) std::memcpy(dst.data() + a.size_bytes(), b.data(), b.size_bytes());
        };
        return peer_.try_prepare(input_bytes(), std::ref(pack));
    }
    // Only the worker computes. Rejection leaves the named frame with its
    // caller. The receipt counts input bytes and carries the callback reply.
    [[nodiscard]] result<PipelineCompletion> submit(context ctx, bulk::Frame&& frame) {
        if (frame.bytes().size() != input_bytes() || peer_.on_worker_thread()) return reject(status::invalid);
        auto pending = peer_.ask(ctx, std::move(frame));
        if (!pending) return std::unexpected(pending.error());
        return PipelineCompletion(std::move(*pending));
    }
    [[nodiscard]] auto realtime_stats() const noexcept { return peer_.realtime_stats(); }
    void close() { peer_.close(); }
};
} // namespace axon::task
