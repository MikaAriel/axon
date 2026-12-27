#pragma once

#include "../memory/budget.hpp"
#include "../array.hpp"
#include "pipeline.hpp"

#include <initializer_list>
#include <limits>

namespace axon::detail { struct TiledExchange; }

namespace axon::task {

// References use zero-based indices in the supplied lists, independent of
// execution order. Exactly one node may have no consumers.
struct GraphValue {
    enum class Kind { none, input, node } kind{};
    std::size_t index{};
    static constexpr GraphValue input(std::size_t i) { return {Kind::input, i}; }
    static constexpr GraphValue node(std::size_t i) { return {Kind::node, i}; }
};
struct GraphNode {
    NumericPlan plan;
    GraphValue a, b{};
};
// Prepared from operation descriptions. Inputs are examples, never retained.
struct ArrayNode {
    NumericOptions options;
    GraphValue a, b{};
};
class ArrayGraphPlan {
    struct Storage;
    std::shared_ptr<Storage> state_;
    friend struct axon::detail::TiledExchange;
    int execute_impl(std::span<const Array>, Array&, std::size_t, const Array*, Array*,
                     axon::detail::TiledExchange* = nullptr) const;
public:
    ArrayGraphPlan(const ArrayContext&, std::span<const ArrayNode>,
                   std::span<const Array> inputs, const Array& output,
                   unsigned slots = 1, bool bulk = false);
    // Select a scheduling mode for this plan only. The context, device
    // allocations and default mode of other plans remain unchanged.
    ArrayGraphPlan(const ArrayContext&, std::span<const ArrayNode>,
                   std::span<const Array> inputs, const Array& output,
                   unsigned slots, bool bulk, ArrayGraphMode mode);
    [[nodiscard]] int try_execute(std::span<const Array>, Array& output) const;
    // One changing device input and one device output, with separate owned,
    // pinned host endpoints. The input is overwritten. A successful return
    // publishes both the device and host outputs after one final stream wait.
    [[nodiscard]] int try_exchange(std::span<const Array> inputs, Array& output,
                                   std::size_t index, const Array& source, Array& destination) const;
    [[nodiscard]] std::size_t intermediate_bytes_per_slot() const noexcept;
    [[nodiscard]] std::string diagnostics() const;
};
struct GraphFailure {
    static constexpr auto no_node = std::numeric_limits<std::size_t>::max();
    status reason;
    std::size_t node = no_node;
    int numeric_status = AXON_OK;
};

// All nodes have one real scalar precision. Complex arrays are interleaved.
// A copy shares the fixed execution slots and the underlying numeric plans.
// External FFT tables must outlive all copies, as for NumericPlan.
class GraphPlan {
    struct Impl;
    std::shared_ptr<Impl> impl_;
public:
    GraphPlan(std::span<const GraphNode> nodes, unsigned slots,
              const std::shared_ptr<memory::MemoryBudget>& budget);
    GraphPlan(std::initializer_list<GraphNode> nodes, unsigned slots,
              const std::shared_ptr<memory::MemoryBudget>& budget)
        : GraphPlan(std::span(nodes), slots, budget) {}
    [[nodiscard]] std::size_t output_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_bytes_per_slot() const noexcept;
    [[nodiscard]] std::span<const std::size_t> input_counts() const noexcept;
    [[nodiscard]] unsigned precision() const noexcept;

    // No queue wait, re-tuning or heap fallback. On failure discard the output.
    template<math::Real T>
    [[nodiscard]] std::expected<void, GraphFailure> execute(context ctx,
            std::span<const std::span<const T>> inputs, std::span<T> output) const noexcept;

    // Only the final node writes into the endpoint frame. Sending it is
    // separate, so a slow subscriber cannot monopolize a compute slot.
    template<math::Real T, class Endpoint>
    [[nodiscard]] std::expected<bulk::Frame, status> prepare_frame(
            Endpoint& peer, context ctx, std::span<const std::span<const T>> inputs) const {
        if (precision() != sizeof(T) * 8) return std::unexpected(status::invalid);
        return prepare_checked(peer, ctx, output_bytes(),
            [&](std::span<std::byte> data) -> std::expected<std::size_t, status> {
                if (reinterpret_cast<std::uintptr_t>(data.data()) % alignof(T))
                    return std::unexpected(status::invalid);
                auto count = data.size() / sizeof(T);
                auto out = ::new (data.data()) T[count];
                auto result = execute<T>(ctx, inputs, {out, count});
                if (!result) return std::unexpected(result.error().reason);
                return data.size();
            });
    }
};
} // namespace axon::task
