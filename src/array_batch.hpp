#pragma once
#include <axon/array.hpp>
#include "cuda_engine.hpp"
#include <atomic>

namespace axon::task { class ArrayGraphPlan; }

namespace axon::detail {
// Internal synchronous binding. A private output is inaccessible until the
// entire transfer succeeds. Caller-owned results use a full pinned destination.
struct TransferBuffers {
    Array tiles[2], destination;
    std::unique_ptr<TransferEvent> ready[2];
    std::atomic_flag busy{};
    bool failed{};
};
struct TiledExchange {
    TransferBuffers& buffers;
    std::span<const std::byte> source;
    std::span<std::byte> exclusive;
    bool resident{};
    void (*input_consumed)(void*) noexcept {};
    void* token{};
    std::size_t waits{};
    int execute(const task::ArrayGraphPlan&, std::span<const Array>, Array&, std::size_t);
    void upload(CudaEngine&, bool, void*);
    void download(CudaEngine&, bool, const void*);
};
struct GraphCounts {
    std::atomic<std::uint64_t> exchanges{}, upload_bytes{}, download_bytes{};
    std::atomic<std::uint64_t> tiled{}, tile_waits{}, transfer_host_copy{}, resident_uploads{};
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

    // A separate ArrayContext so independent row plans never submit into
    // a stream owned by the caller's graph or a different real-time lane.
    static std::shared_ptr<CudaEngine> isolated_engine(const Runtime&, int device, bool mapped);
    // Used only while preparing a graph of private, same-stream CUDA plans.
    static ArrayPlan prepare(const ArrayContext&, NumericOptions, const Array&, const Array&,
                             const Array&, bool bulk);
    static std::shared_ptr<TransferBuffers> prepare_transfer(const ArrayContext&, std::size_t,
                                                            const ArrayDescriptor* destination);
    static std::size_t share_workspace(std::span<const ArrayPlan* const>);
    int run(std::size_t frame, std::span<const Array> inputs, Array& output, GraphCounts& counts,
            std::size_t index, const Array* source, Array* destination, TiledExchange*);
};
} // namespace axon::detail
