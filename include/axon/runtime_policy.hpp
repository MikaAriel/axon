#pragma once

#include "core/context.hpp"
#include "device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace axon {

enum class ExecutionPolicy { automatic, latency, throughput, realtime };

// A startup adapter for the regular RuntimeOptions and device recommendation
// APIs. Managed limits do not reserve the whole allowance and do not include
// storage owned by applications, the system or third-party libraries.
struct RuntimePolicy {
    ExecutionPolicy policy = ExecutionPolicy::automatic;
    std::optional<std::size_t> memory_limit{};  // managed bytes, zero permits no reservations
    std::uint64_t deadline_us{};               // relative to each request, zero means no deadline

    // Numeric calls take their input and output buffers from the caller.
    // For an output-frame pipeline, use recommend() to size frames by shape.
    [[nodiscard]] RuntimeOptions options(const hardware::Profile& hw) const {
        RuntimeOptions o;
        o.profile = objective(o.profile);
        o.numeric_only = policy != ExecutionPolicy::throughput;
        o.managed_budget = budget(hw);
        if (policy == ExecutionPolicy::realtime) {
            o.workload = Workload::thread;
            o.thread_endpoint = ThreadEndpoint::local;
            o.pool_policy = PoolPolicy::required;
            o.memory_budget = o.frame_bytes;
            o.optimization = Optimization::manual;
            o.realtime.emplace();
        }
        apply_budgets(o);
        return o;
    }
    [[nodiscard]] RuntimeOptions options() const { return options(hardware::detect()); }

    // Keep reviewed device rules and all shape, pool and queue checks in one
    // place. Realtime uses the local endpoint, with no affinity or FIFO change.
    [[nodiscard]] device::Recommendation recommend(const hardware::Profile& hw,
                                                     device::Request request) const {
        request.profile = objective(request.profile);
        if (policy == ExecutionPolicy::realtime) {
            request.workload = Workload::thread;
            request.pool_policy = PoolPolicy::required;
        }
        request.managed_budget = budget(hw, request.managed_budget);
        auto result = device::recommend(hw, request);
        if (policy == ExecutionPolicy::realtime) result.options.realtime.emplace();
        apply_budgets(result.options);
        return result;
    }
    [[nodiscard]] device::Recommendation recommend(device::Request request) const {
        return recommend(hardware::detect(), std::move(request));
    }

    // Start the budget before submission. No preemption of in-flight math.
    [[nodiscard]] context request_context(std::stop_token stop = {}) const {
        if (!deadline_us) return {clock::time_point::max(), stop};
        return context::for_timeout(timeout(), stop);
    }

private:
    [[nodiscard]] clock::duration timeout() const {
        using namespace std::chrono;
        constexpr auto max = duration_cast<microseconds>(clock::duration::max()).count();
        if (deadline_us > static_cast<std::uint64_t>(max))
            throw std::invalid_argument("deadline_us exceeds the steady clock range");
        return duration_cast<clock::duration>(microseconds(deadline_us));
    }
    [[nodiscard]] Profile objective(Profile fallback) const {
        (void)timeout();
        switch (policy) {
            case ExecutionPolicy::automatic: return fallback;
            case ExecutionPolicy::latency:
            case ExecutionPolicy::realtime: return Profile::latency;
            case ExecutionPolicy::throughput: return Profile::throughput;
        }
        throw std::invalid_argument("invalid execution policy");
    }
    [[nodiscard]] std::shared_ptr<memory::MemoryBudget> budget(
            const hardware::Profile& hw, std::shared_ptr<memory::MemoryBudget> shared = {}) const {
        std::uint64_t limit = memory_limit.value_or(std::numeric_limits<std::size_t>::max());
        if (hw.memory_limit) limit = std::min(limit, *hw.memory_limit);
        if (hw.physical_memory) limit = std::min(limit, hw.physical_memory);
        if (shared) {
            if (shared->stats().limit_bytes > limit)
                throw std::invalid_argument("shared budget exceeds runtime memory limit");
            return shared;
        }
        return std::make_shared<memory::MemoryBudget>(static_cast<std::size_t>(limit));
    }
    void apply_budgets(RuntimeOptions& o) const {
        const auto limit = o.managed_budget->stats().limit_bytes;
        o.calibration_budget_bytes = o.realtime ? 0 : std::min(o.calibration_budget_bytes, limit);
        if (o.pool_policy == PoolPolicy::required && o.memory_budget > limit)
            throw std::invalid_argument("fixed frame pool exceeds runtime memory limit");
    }
};

} // namespace axon
