#include <axon/task/graph.hpp>
#include "numeric_validation.hpp"

#include <algorithm>
#include <bit>
#include <vector>

namespace axon::task {
namespace {
using Kind = GraphValue::Kind;
using Budget = std::shared_ptr<memory::MemoryBudget>;
template<class T> using List = std::vector<T, memory::BudgetAllocator<T>>;
using memory::BudgetAllocator;
constexpr auto none = GraphFailure::no_node;

struct Shape {
    std::uint64_t rows, columns, stride;
    bool complex;
    bool operator==(const Shape&) const = default;
};

Shape output(const NumericOptions& o) {
    if (o.op == AXON_NUMERIC_MATMUL) return {o.m, o.n, o.n, false};
    return {o.op == AXON_NUMERIC_RFFT ? o.n / 2 + 1 : o.n, 1, 1, o.op != AXON_NUMERIC_IRFFT};
}
Shape operand(const NumericOptions& o, bool second) {
    if (o.op == AXON_NUMERIC_MATMUL)
        return second ? Shape{o.k, o.n, o.k == 1 ? o.n : o.ldb, false}
                      : Shape{o.m, o.k, o.m == 1 ? o.k : o.lda, false};
    return {o.op == AXON_NUMERIC_IRFFT ? o.n / 2 + 1 : o.n, 1, 1, o.op != AXON_NUMERIC_RFFT};
}
struct Step {
    GraphNode op;
    std::size_t original, offset{}, last{};
};
struct Region { std::size_t offset, bytes, last; };

std::size_t aligned(std::size_t size) {
    constexpr auto mask = memory::block_alignment - 1;
    if (size > PTRDIFF_MAX - mask) throw std::length_error("AXON graph size overflow");
    return (size + mask) & ~mask;
}
} // namespace

struct GraphPlan::Impl {
    List<Step> steps;
    List<std::size_t> inputs;
    List<std::optional<memory::Buffer>> storage;
    GraphWorkspace workspace;
    std::atomic<std::uint64_t> free{};

    Impl(std::span<const GraphNode> nodes, unsigned slots, const Budget& budget, GraphLayout layout)
        : steps(BudgetAllocator<Step>{budget}), inputs(BudgetAllocator<std::size_t>{budget}),
          storage(BudgetAllocator<std::optional<memory::Buffer>>{budget}) {
        if (!budget || nodes.empty() || !slots || slots > 64)
            throw std::invalid_argument("graph requires a budget, nodes and 1..64 slots");
        if (layout != GraphLayout::whole_regions && layout != GraphLayout::compact)
            throw std::invalid_argument("invalid graph layout");
        // Discard planning temporaries before reserving execution storage.
        compile(nodes, budget, layout);
        const auto bytes = workspace.reserved_bytes;
        if (bytes) {
            memory::Pool pool({{bytes, slots, slots}}, budget);
            storage.resize(slots);
            if (!pool.try_acquire_batch(bytes, storage)) throw std::bad_alloc{};
        }
        free.store(~std::uint64_t{} >> (64 - slots), std::memory_order_relaxed);
    }

    void compile(std::span<const GraphNode> nodes, const Budget& budget, GraphLayout layout) {
        const auto count = nodes.size();
        steps.reserve(count);
        List<std::size_t> order(count, none, BudgetAllocator<std::size_t>{budget});
        List<Shape> shapes{BudgetAllocator<Shape>{budget}};
        const auto bits = nodes.front().plan.options().precision;
        // Validate all edges before using an index or allocating payloads.
        for (const auto& node : nodes) {
            const auto& o = node.plan.options();
            const auto req = node.plan.requirements();
            if (o.precision != bits || o.inplace || req.execution_scratch_bytes)
                throw std::invalid_argument("graph requires uniform precision and out-of-place nodes");
            auto check = [&](GraphValue v, std::size_t length, Shape expected) {
                if (!length && v.kind == Kind::none) return;
                if (length && v.kind == Kind::node && v.index < count &&
                    output(nodes[v.index].plan.options()) == expected) return;
                if (length && v.kind == Kind::input && v.index < 2 * count) {
                    if (v.index >= inputs.size()) {
                        inputs.resize(v.index + 1);
                        shapes.resize(inputs.size());
                    }
                    if (!inputs[v.index] || shapes[v.index] == expected) {
                        inputs[v.index] = length;
                        shapes[v.index] = expected;
                        return;
                    }
                }
                throw std::invalid_argument("invalid graph operand, shape or stride");
            };
            check(node.a, req.a_count, operand(o, false));
            check(node.b, req.b_count, operand(o, true));
        }
        if (std::ranges::find(inputs, 0) != inputs.end())
            throw std::invalid_argument("graph input indices must be dense");
        // Stable topological order. Remap references once, never at execute().
        while (steps.size() != count) {
            auto start = steps.size();
            for (std::size_t i = 0; i < count; ++i) {
                if (order[i] != none) continue;
                auto ready = [&](GraphValue v) { return v.kind != Kind::node || order[v.index] != none; };
                if (!ready(nodes[i].a) || !ready(nodes[i].b)) continue;
                const auto current = order[i] = steps.size();
                auto& step = steps.emplace_back(Step{nodes[i], i, 0, current});
                for (auto* v : {&step.op.a, &step.op.b}) {
                    if (v->kind != Kind::node) continue;
                    v->index = order[v->index];
                    steps[v->index].last = current;
                }
            }
            if (start == steps.size()) throw std::invalid_argument("graph cycle");
        }
        // The remap table is dead. Reuse it for bytes released *after*
        // each consumer and then, if requested, for candidate offsets.
        std::ranges::fill(order, 0);
        std::size_t live = 0;
        auto& bytes = workspace.whole_region_bytes;
        List<Region> regions{BudgetAllocator<Region>{budget}};
        for (std::size_t i = 0; i + 1 < count; ++i) {
            auto& step = steps[i];
            if (step.last == i) throw std::invalid_argument("multiple graph outputs");
            const auto size = aligned(step.op.plan.requirements().output_bytes);
            Region* best = nullptr;
            for (auto& r : regions)
                if (r.last < i && r.bytes >= size && (!best || r.bytes < best->bytes)) best = &r;
            if (!best) {
                if (size > PTRDIFF_MAX - bytes) throw std::length_error("graph workspace overflow");
                best = &regions.emplace_back(Region{bytes, size, step.last});
                bytes += size;
            }
            step.offset = best->offset;
            best->last = step.last;
            // Each live value has its own whole region, so both sums
            // are bounded by the checked, aligned region total.
            live += size;
            order[step.last] += size;
            workspace.live_peak_bytes = std::max(workspace.live_peak_bytes, live);
            live -= order[i];
        }
        workspace.reserved_bytes = bytes;
        if (layout == GraphLayout::compact && workspace.live_peak_bytes < bytes)
            compact(regions, order);
    }

    void compact(List<Region>& active, List<std::size_t>& offsets) {
        // One bounded trial at the aligned lower bound. Live intervals are
        // sorted by address. Gaps implicitly split and coalesce. The old
        // region count bounds the number of simultaneously live values.
        active.clear();
        const auto limit = workspace.live_peak_bytes;
        for (std::size_t i = 0; i + 1 < steps.size(); ++i) {
            std::erase_if(active, [i](const Region& r) { return r.last < i; });
            const auto size = aligned(steps[i].op.plan.requirements().output_bytes);
            auto best = active.end();
            std::size_t begin = 0, smallest = none;
            for (auto it = active.begin(); ; ++it) {
                const auto end = it == active.end() ? limit : it->offset;
                const auto gap = end - begin;
                if (gap >= size && gap < smallest) {
                    smallest = gap;
                    best = it;
                    // Alternate ends so adjacent chain outputs always fit
                    // even when the next output grows.
                    offsets[i] = i % 2 ? end - size : begin;
                }
                if (it == active.end()) break;
                begin = it->offset + it->bytes;
            }
            if (smallest == none) return; // Preserve all original offsets.
            active.insert(best, Region{offsets[i], size, steps[i].last});
        }
        for (std::size_t i = 0; i + 1 < steps.size(); ++i)
            steps[i].offset = offsets[i];
        workspace.reserved_bytes = limit;
    }
};

GraphPlan::GraphPlan(std::span<const GraphNode> nodes, unsigned slots, const Budget& budget)
    : GraphPlan(nodes, slots, budget, GraphLayout::whole_regions) {}
GraphPlan::GraphPlan(std::span<const GraphNode> nodes, unsigned slots, const Budget& budget, GraphLayout layout)
    : impl_(std::allocate_shared<Impl>(BudgetAllocator<Impl>{budget}, nodes, slots, budget, layout)) {}
std::size_t GraphPlan::workspace_bytes_per_slot() const noexcept { return impl_->workspace.reserved_bytes; }
GraphWorkspace GraphPlan::workspace_layout() const noexcept { return impl_->workspace; }
std::size_t GraphPlan::step_count() const noexcept { return impl_->steps.size(); }
GraphLifetime GraphPlan::lifetime(std::size_t i) const {
    const auto& s = impl_->steps.at(i);
    return {s.original, s.last, s.op.plan.requirements().output_bytes,
            i + 1 == step_count() ? std::nullopt : std::optional{s.offset}};
}
std::size_t GraphPlan::output_bytes() const noexcept {
    return impl_->steps.back().op.plan.requirements().output_bytes;
}
std::span<const std::size_t> GraphPlan::input_counts() const noexcept { return impl_->inputs; }
unsigned GraphPlan::precision() const noexcept { return impl_->steps.back().op.plan.options().precision; }

template<math::Real T>
std::expected<void, GraphFailure> GraphPlan::execute(context ctx,
        std::span<const std::span<const T>> inputs, std::span<T> out) const noexcept {
    return run<T,false>(ctx, inputs, out, {});
}

template<math::Real T, bool observe>
std::expected<void, GraphFailure> GraphPlan::run(context ctx,
        std::span<const std::span<const T>> inputs, std::span<T> out, Observer observer) const noexcept {
    using namespace axon::detail::validation;
    const auto invalid = std::unexpected(GraphFailure{status::invalid});
    if (precision() != sizeof(T) * 8 || inputs.size() != impl_->inputs.size() ||
        out.size() != output_bytes() / sizeof(T) || !out.data() || !fits(out.data(), out.size()) ||
        reinterpret_cast<std::uintptr_t>(out.data()) % alignof(T)) return invalid;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto in = inputs[i];
        if (in.size() < impl_->inputs[i] || !in.data() || !fits(in.data(), in.size()) ||
            reinterpret_cast<std::uintptr_t>(in.data()) % alignof(T) ||
            overlaps(in.data(), in.size(), out.data(), out.size())) return invalid;
    }
    for (const auto& step : impl_->steps) {
        const auto& o = step.op.plan.options();
        if (o.twiddles && overlaps(static_cast<T*>(o.twiddles), o.n, out.data(), out.size())) return invalid;
    }
    if (ctx.stop.stop_requested()) return std::unexpected(GraphFailure{status::cancelled});
    if (clock::now() >= ctx.deadline) return std::unexpected(GraphFailure{status::expired});
    auto& mask = impl_->free;
    auto bits = mask.load(std::memory_order_relaxed);
    do {
        if (!bits) return std::unexpected(GraphFailure{status::busy});
    } while (!mask.compare_exchange_weak(bits, bits & (bits - 1), std::memory_order_acquire));
    const auto index = std::countr_zero(bits);
    struct Return {
        std::atomic<std::uint64_t>& mask;
        int index;
        ~Return() { mask.fetch_or(std::uint64_t{1} << index, std::memory_order_release); }
    } guard{mask, index};
    auto* base = impl_->workspace.reserved_bytes ? impl_->storage[index]->bytes().data() : nullptr;
    auto read = [&](GraphValue v) -> const T* {
        if (v.kind == Kind::input) return inputs[v.index].data();
        if (v.kind == Kind::node) return reinterpret_cast<T*>(base + impl_->steps[v.index].offset);
        return nullptr;
    };
    const auto& steps = impl_->steps;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const auto& step = steps[i];
        const auto& node = step.op;
        const auto req = node.plan.requirements();
        const bool final = i + 1 == steps.size();
        if constexpr (observe)
            if (!final) observer.mark(observer.data, true, step.original + 1, req.output_bytes);
        auto* dst = final ? out.data()
                    : ::new (base + step.offset) T[req.output_count];
        const auto result = node.plan.try_execute(read(node.a), req.a_count,
                read(node.b), req.b_count, dst, req.output_count);
        auto fail = [&](status reason, int numeric = AXON_OK) {
            // The slot is about to return to the pool. Close all remaining
            // logical lifetimes, including an unfinished destination.
            if constexpr (observe)
                for (std::size_t j = 0; j <= i && j + 1 < steps.size(); ++j)
                    if (steps[j].last >= i) observer.mark(observer.data, false, steps[j].original + 1, 0);
            return std::unexpected(GraphFailure{reason, step.original, numeric});
        };
        if (!result) return fail(status::busy);
        if (*result) return fail(*result == AXON_INTERNAL ? status::internal : status::invalid, *result);
        if (ctx.stop.stop_requested()) return fail(status::cancelled);
        if (clock::now() >= ctx.deadline) return fail(status::expired);
        if constexpr (observe) {
            auto release = [&](GraphValue v) {
                if (v.kind == Kind::node && steps[v.index].last == i)
                    observer.mark(observer.data, false, steps[v.index].original + 1, 0);
            };
            release(node.a);
            if (node.a.kind != node.b.kind || node.a.index != node.b.index) release(node.b);
        }
    }
    return {};
}
template std::expected<void, GraphFailure> GraphPlan::execute<float>(
    context, std::span<const std::span<const float>>, std::span<float>) const noexcept;
template std::expected<void, GraphFailure> GraphPlan::execute<double>(
    context, std::span<const std::span<const double>>, std::span<double>) const noexcept;
template std::expected<void, GraphFailure> GraphPlan::run<float,true>(
    context, std::span<const std::span<const float>>, std::span<float>, Observer) const noexcept;
template std::expected<void, GraphFailure> GraphPlan::run<double,true>(
    context, std::span<const std::span<const double>>, std::span<double>, Observer) const noexcept;
} // namespace axon::task
