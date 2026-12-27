#pragma once
#include <axon/array.hpp>
#include "cuda_engine.hpp"
#include <atomic>

namespace axon::detail {
struct GraphCounts {
    std::atomic<std::uint64_t> staged{}, chained{}, replay{}, captures{}, failures{};
};

// One batch belongs to exactly one private graph frame. Step plans are
// private to the graph, with one kernel and workspace per frame index.
struct ArrayBatch {
    struct Call {
        const ArrayPlan* plan;
        const Array* a;
        const Array* b;
        Array* out;
    };
    std::vector<Call, memory::BudgetAllocator<Call>> calls;
    using Binding = std::weak_ptr<void>;
    std::vector<Binding, memory::BudgetAllocator<Binding>> bindings;
    std::unique_ptr<CudaReplay> replay;
    bool disabled = false;
    explicit ArrayBatch(const std::shared_ptr<memory::MemoryBudget>& budget)
        : calls(memory::BudgetAllocator<Call>{budget}), bindings(memory::BudgetAllocator<Binding>{budget}) {}

    int run(std::size_t frame, std::span<const Array> inputs, Array& output, GraphCounts& counts);
};
} // namespace axon::detail
