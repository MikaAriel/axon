#include <axon/task/graph.hpp>
#include "array_batch.hpp"
#include "array_region.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace axon::task {
namespace {
using Kind = GraphValue::Kind;
using Budget = std::shared_ptr<memory::MemoryBudget>;
using memory::BudgetAllocator;
template<class T> using List = std::vector<T,BudgetAllocator<T>>;
constexpr auto none = std::size_t(-1);
void expect(bool condition) {
    if (!condition) throw std::invalid_argument("invalid AXON array graph");
}
struct Region {
    std::size_t last, buffer;
    ArrayDescriptor shape;
};
struct Step {
    ArrayPlan plan;
    GraphValue a, b;
    std::size_t dest, node;
};
struct FrameSlot {
    List<Array> buffers;
    List<ArrayRead> leases;
    axon::detail::ArrayBatch batch;
    FrameSlot(const Budget& budget,std::size_t inputs)
        : buffers(BudgetAllocator<Array>{budget}), leases(inputs,BudgetAllocator<ArrayRead>{budget}),
          batch(budget) {}
    const Array& value(GraphValue id, std::span<const Array> inputs) const {
        static const Array missing;
        if (id.kind == Kind::none) return missing;
        return id.kind == Kind::input ? inputs[id.index] : buffers[id.index];
    }
};
} // namespace

struct ArrayGraphPlan::Storage {
    List<Step> steps;
    List<FrameSlot> frames;
    std::size_t count{}, bytes{}, allocations{}, resized_views{}, workspace{};
    std::atomic<std::uint64_t> available{};
    ArrayGraphMode mode;
    bool chain = false;
    axon::detail::GraphCounts counts;

    Storage(const ArrayContext& ctx,std::span<const ArrayNode> nodes,
            std::span<const Array> inputs,const Array& output,unsigned slots,bool bulk,ArrayGraphMode requested)
        : steps(BudgetAllocator<Step>{ctx.managed_budget()}),
          frames(BudgetAllocator<FrameSlot>{ctx.managed_budget()}),count(inputs.size()),mode(requested) {
        expect(mode==ArrayGraphMode::staged || mode==ArrayGraphMode::chained || mode==ArrayGraphMode::replay);
        expect(!nodes.empty() && slots && slots<=64 && count && output);
        int target=ctx.preferred_device();
        auto observe=[&](const Array& v) {
            expect(bool(v));
            const auto device=v.descriptor().device;
            if (device>=0) {
                if (target==-2) target=device;
                expect(target==device);
            }
        };
        observe(output);
        for (const auto& v : inputs) observe(v);
        if (target==-2) target=-1;
        // Iterative topological order also rejects cycles and disconnected sinks.
        auto budget=ctx.managed_budget();
        BudgetAllocator<std::size_t> indices{budget};
        List<std::size_t> order(indices), degrees(nodes.size(),indices), last(nodes.size(),indices),
                          dest(nodes.size(),none,indices);
        List<List<std::size_t>> successors{BudgetAllocator<List<std::size_t>>{budget}};
        successors.reserve(nodes.size());
        for (std::size_t i=0;i<nodes.size();++i) successors.emplace_back(indices);
        List<unsigned char> used(count,BudgetAllocator<unsigned char>{budget});
        for (std::size_t i=0;i<nodes.size();++i) {
            const auto& node=nodes[i];
            expect(node.a.kind!=Kind::none && ((node.b.kind!=Kind::none)==(node.options.op==AXON_NUMERIC_MATMUL)));
            for (auto v : {node.a,node.b}) {
                if (v.kind==Kind::input) {
                    expect(v.index<count);
                    used[v.index]=true;
                } else if (v.kind==Kind::node) {
                    expect(v.index<nodes.size());
                    ++degrees[i];
                    successors[v.index].push_back(i);
                } else expect(v.kind==Kind::none);
            }
            if (!degrees[i]) order.push_back(i);
        }
        expect(std::ranges::find(used,false)==used.end());
        std::size_t sinks=0;
        for (std::size_t i=0;i<order.size();++i) {
            const auto j=order[i];
            if (successors[j].empty()) ++sinks;
            for (auto v : {nodes[j].a,nodes[j].b}) if (v.kind==Kind::node) last[v.index]=i;
            for (auto k : successors[j]) if (!--degrees[k]) order.push_back(k);
        }
        expect(order.size()==nodes.size() && sinks==1);
        frames.reserve(slots);
        for (unsigned i=0;i<slots;++i) frames.emplace_back(budget,count);
        const bool share=ctx.preferred_device()>=0 && mode!=ArrayGraphMode::staged;
        List<Region> regions{BudgetAllocator<Region>{budget}};
        for (std::size_t i=0;i<order.size();++i) {
            const auto j=order[i];
            auto [o,a,b]=nodes[j];
            if (a.kind==Kind::node) a.index=dest[a.index];
            if (b.kind==Kind::node) b.index=dest[b.index];
            if (i+1<order.size()) {
                ArrayDescriptor d{};
                d.device=target;
                d.precision=o.precision;
                d.rows=o.op==AXON_NUMERIC_MATMUL ? o.m : o.op==AXON_NUMERIC_RFFT ? o.n/2+1 : o.n;
                d.columns=d.stride=o.op==AXON_NUMERIC_MATMUL ? o.n : 1;
                d.complex_data=o.op!=AXON_NUMERIC_MATMUL && o.op!=AXON_NUMERIC_IRFFT;
                auto k=regions.size();
                for (std::size_t pos=0;pos<regions.size();++pos) {
                    const auto& r=regions[pos];
                    if (r.last<i && axon::detail::region_fits(r.shape,d) &&
                        (k==regions.size() || r.shape.bytes<regions[k].shape.bytes)) k=pos;
                }
                if (k==regions.size()) {
                    dest[j]=frames.front().buffers.size();
                    for (auto& f : frames) f.buffers.push_back(ctx.empty(d));
                    auto shape=frames.front().buffers.back().descriptor();
                    expect(shape.bytes<=SIZE_MAX-bytes);
                    bytes+=shape.bytes;
                    ++allocations;
                    regions.push_back({last[j],dest[j],shape});
                } else {
                    auto& r=regions[k];
                    r.last=last[j];
                    dest[j]=r.buffer;
                    if (d.rows!=r.shape.rows || d.columns!=r.shape.columns) {
                        // Each step retains its own logical descriptor. The frame
                        // holds a single allocation and non-overlapping lifetimes.
                        dest[j]=frames.front().buffers.size();
                        for (auto& f : frames)
                            f.buffers.push_back(axon::detail::ArrayRegion::view(f.buffers[r.buffer],d));
                        ++resized_views;
                    }
                }
            }
            o.slots=slots;
            const auto& f=frames.front();
            const auto& result=dest[j]==none ? output : f.buffers[dest[j]];
            auto plan=share ? axon::detail::ArrayBatch::prepare(ctx,o,f.value(a,inputs),f.value(b,inputs),result,bulk)
                            : ctx.prepare(o,f.value(a,inputs),f.value(b,inputs),result,bulk);
            steps.push_back({std::move(plan),a,b,dest[j],j});
        }
        chain = mode!=ArrayGraphMode::staged && target>=0 &&
                std::ranges::all_of(steps,[target](const Step& s){ return s.plan.device()==target; });
        if (share) {
            expect(chain);
            List<const ArrayPlan*> plans{BudgetAllocator<const ArrayPlan*>{budget}};
            plans.reserve(steps.size());
            for (const auto& step:steps) plans.push_back(&step.plan);
            workspace=axon::detail::ArrayBatch::share_workspace(plans);
        }
        if (chain) for (auto& f : frames) {
            f.batch.calls.reserve(steps.size());
            if (mode==ArrayGraphMode::replay) f.batch.bindings.resize(count+1);
        }
        available=~std::uint64_t{}>>(64-slots);
    }
};

ArrayGraphPlan::ArrayGraphPlan(const ArrayContext& ctx,std::span<const ArrayNode> nodes,
                               std::span<const Array> inputs,const Array& output,unsigned slots,bool bulk)
    : ArrayGraphPlan(ctx,nodes,inputs,output,slots,bulk,ctx.graph_mode()) {}

ArrayGraphPlan::ArrayGraphPlan(const ArrayContext& ctx,std::span<const ArrayNode> nodes,
                               std::span<const Array> inputs,const Array& output,unsigned slots,bool bulk,
                               ArrayGraphMode mode)
    : state_(std::allocate_shared<Storage>(BudgetAllocator<Storage>{ctx.managed_budget()},
                                          ctx,nodes,inputs,output,slots,bulk,mode)) {}

std::size_t ArrayGraphPlan::intermediate_bytes_per_slot() const noexcept { return state_->bytes; }

std::string ArrayGraphPlan::diagnostics() const {
    const auto& p=*state_;
    std::ostringstream s;
    s << R"({"mode":")" << (p.mode==ArrayGraphMode::staged ? "staged" :
                             p.mode==ArrayGraphMode::chained ? "chained" : "replay")
      << R"(","slots":)" << p.frames.size()
      << R"(,"intermediate_bytes":)" << p.bytes
      << R"(,"intermediate_slots":)" << p.allocations
      << R"(,"intermediate_reshapes":)" << p.resized_views
      << R"(,"shared_workspace_per_slot":)" << p.workspace
      << R"(,"host_exchanges":)" << p.counts.exchanges.load()
      << R"(,"upload_bytes":)" << p.counts.upload_bytes.load()
      << R"(,"download_bytes":)" << p.counts.download_bytes.load()
      << R"(,"tiled_exchanges":)" << p.counts.tiled.load()
      << R"(,"tile_waits":)" << p.counts.tile_waits.load()
      << R"(,"transfer_host_copy_bytes":)" << p.counts.transfer_host_copy.load()
      << R"(,"resident_uploads":)" << p.counts.resident_uploads.load()
      << R"(,"staged_calls":)" << p.counts.staged.load()
      << R"(,"chained_calls":)" << p.counts.chained.load()
      << R"(,"replay_calls":)" << p.counts.replay.load()
      << R"(,"captures":)" << p.counts.captures.load()
      << R"(,"capture_failures":)" << p.counts.failures.load()
      << R"(,"node_indices":[)";
    for (const auto& step : p.steps) {
        if (&step!=&p.steps.front()) s << ',';
        s << step.node;
    }
    s << R"(],"nodes":[)";
    for (const auto& step : p.steps) {
        if (&step!=&p.steps.front()) s << ',';
        s << step.plan.diagnostics();
    }
    s << "]}";
    return s.str();
}

int ArrayGraphPlan::try_execute(std::span<const Array> inputs, Array& output) const {
    return execute_impl(inputs,output,none,nullptr,nullptr);
}

int ArrayGraphPlan::try_exchange(std::span<const Array> inputs, Array& output, std::size_t index,
                                 const Array& source, Array& destination) const {
    expect(state_->chain && index < inputs.size() && source && destination);
    return execute_impl(inputs,output,index,&source,&destination);
}

int ArrayGraphPlan::execute_impl(std::span<const Array> inputs, Array& output, std::size_t changing,
                                 const Array* source, Array* destination, axon::detail::TiledExchange* tiled) const {
    auto& p=*state_;
    expect(inputs.size()==p.count && output);
    const auto& y=output.descriptor();
    for (const auto& input : inputs) {
        const auto& d=input.descriptor();
        const auto xaddr=reinterpret_cast<uintptr_t>(d.data), yaddr=reinterpret_cast<uintptr_t>(y.data);
        if (y.device==d.device && xaddr<yaddr+y.bytes && yaddr<xaddr+d.bytes) return AXON_ALIAS;
    }
    auto bits=p.available.load(std::memory_order_relaxed);
    do {
        if (!bits) return AXON_NUMERIC_BUSY;
    } while (!p.available.compare_exchange_weak(bits,bits&(bits-1),std::memory_order_acquire));
    struct Release {
        Storage& p;
        std::uint64_t mask;
        ~Release() { p.available.fetch_or(mask,std::memory_order_release); }
    } guard{p,bits&(~bits+1)};
    const auto index=std::countr_zero(bits);
    auto& slot=p.frames[index];
    struct Unlock {
        FrameSlot& frame;
        ~Unlock() {
            frame.batch.calls.clear();
            for (auto& lease : frame.leases) lease=ArrayRead{};
        }
    } unlock{slot};
    for (std::size_t i=0;i<inputs.size();++i) {
        if (i == changing) continue; // exclusively leased by ArrayBatch
        int status;
        slot.leases[i]=inputs[i].try_read(status);
        if (!slot.leases[i]) return status;
    }
    for (bool run : {false,true}) {
        for (const auto& step : p.steps) {
            const auto& a=slot.value(step.a,inputs);
            const auto& b=slot.value(step.b,inputs);
            auto& out=step.dest==none ? output : slot.buffers[step.dest];
            if (!run) {
                step.plan.validate(a,b,out);
                if (p.chain) slot.batch.calls.push_back({&step.plan,&a,&b,&out});
            }
            else if (auto status=step.plan.try_execute(a,b,out)) return status;
        }
        if (p.chain) return slot.batch.run(index,inputs,output,p.counts,changing,source,destination,tiled);
    }
    ++p.counts.staged;
    return AXON_OK;
}
} // namespace axon::task

namespace axon::detail {
int TiledExchange::execute(const task::ArrayGraphPlan& graph, std::span<const Array> inputs,
                           Array& out, std::size_t index) {
    if (!graph.state_->chain || index >= inputs.size() || !out ||
        source.empty() || source.size()!=inputs[index].descriptor().bytes ||
        (resident ? !exclusive.empty() :
            buffers.destination ? !exclusive.empty() : exclusive.size()!=out.descriptor().bytes))
        throw std::invalid_argument("invalid bounded transfer");
    if (buffers.busy.test_and_set(std::memory_order_acquire)) return AXON_NUMERIC_BUSY;
    struct Unlock {
        TransferBuffers& b;
        ~Unlock() { b.busy.clear(std::memory_order_release); }
    } guard{buffers};
    if (buffers.failed) throw std::runtime_error("discard failed CUDA transfer");
    auto* dest = !resident && buffers.destination ? &buffers.destination : nullptr;
    return graph.execute_impl(inputs,out,index,nullptr,dest,this);
}
} // namespace axon::detail
