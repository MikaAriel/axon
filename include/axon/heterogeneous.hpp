#pragma once
#include "residency.hpp"
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace axon::hetero {
// Fixed W[rows,inner] times varying X[inner,columns], row-major Y[rows,columns].
struct Product { std::size_t rows, inner, columns; unsigned bits; };
enum class Shard { cpu, gpu };
enum class Exchange { dma, mapped, gdr };
enum class Schedule { overlap, serial, worker };
struct Placement {
    std::size_t cpu_rows{};
    Exchange exchange{};
    Schedule schedule{};
    bool lt{};
    unsigned cpu_provider{}; // AXON_NUMERIC_* provider, CPU rows only
};
struct Resources {
    int device{-1}; // explicit CUDA ordinal, or -1 for CPU only
    bool allow_mapped{};
    std::size_t bar_bytes{};
    MemoryLimits limits{};
    bool blocking_event{}; // compare event waits with AXON's host exchange fence
};
struct Storage {
    std::size_t host{}, device{}, pinned{}, physical{}, allocations{}, weight_upload{};
};
struct Run {
    std::size_t h2d{}, d2h{}, local{}, mapped{}, gdr{}, fences{};
    std::uint64_t cpu_begin{}, cpu_end{}, submit_begin{}, submit_end{}, gpu_done{}, join{};
    // Separate instrumented trial only. Host timestamps above are relative ns.
    std::uint64_t gpu_interval{}, overlap_lower{};
};
struct Observation {
    Placement placement;
    std::uint64_t p50_ns{}, p99_ns{}, setup_ns{};
    Storage memory;
};
// Inputs must be matched complete host-to-host calibration measurements,
// including contention. Returns an index, never an instruction to resubmit.
std::size_t select(std::span<const Observation>, MemoryLimits, std::uint64_t expected_calls);

class RowEngine {
    friend class RowPlan;
    struct State;
    std::shared_ptr<State> state_;
public:
    explicit RowEngine(Resources = {});
    [[nodiscard]] bool mapped() const noexcept;
    [[nodiscard]] std::size_t peak_bytes() const;
};

// One outstanding command per engine. A busy engine rejects before input
// consumption. All copies of a plan's data and its stream outlive the engine
// handle. A compute failure invalidates the engine, results and all borrowed
// spans. Unconfirmed DMA completion or GDR teardown quarantines the plan's
// allocations and reservations until process exit.
class RowPlan {
    struct State;
    std::unique_ptr<State> state_;
    Run call(const void*, std::size_t, void*, std::size_t, unsigned, std::size_t, bool);
    void* binding(bool output, unsigned bits, std::size_t& count);
public:
    RowPlan(const RowEngine&, Product, Placement, std::span<const std::byte> weights);
    ~RowPlan();
    RowPlan(const RowPlan&) = delete;
    RowPlan& operator=(const RowPlan&) = delete;
    Storage storage() const;
    Placement actual() const;
    const char* cpu_kernel() const;
    // Explicit changes between calls only. Offsets are bytes relative to the
    // shard, never a multi-shard transaction. GPU transfer occurs on next use.
    ResidentInfo weights(Shard) const;
    ResidencyStats weight_stats(Shard) const;
    ResidentKey update_weights(Shard, ResidentKey, std::size_t offset, std::span<const std::byte>);
    // Owned, packed bindings. Caller must not access during execution.
    template<class T> std::span<T> buffer(bool output) {
        static_assert(std::is_same_v<T,float> || std::is_same_v<T,double>);
        std::size_t n{};
        auto* p = static_cast<T*>(binding(output, 8*sizeof(T), n));
        return {p, n};
    }
    Run execute_bound(bool trace = false);
    template<class T>
    Run execute(std::span<const T> x, std::span<T> out, std::size_t stride = 0, bool trace = false) {
        static_assert(std::is_same_v<T,float> || std::is_same_v<T,double>);
        return call(x.data(), x.size(), out.data(), out.size(), 8*sizeof(T), stride, trace);
    }
};
} // namespace axon::hetero
