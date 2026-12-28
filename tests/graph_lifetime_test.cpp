#include <axon/task/graph.hpp>
#include <axon/runtime.hpp>
#include <axon/workload_trace.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <source_location>
#include <string_view>
#include <thread>

#define AXON_PERIODIC_THREAD_ALLOCATIONS
#include "periodic_allocations.hpp"

namespace {
using namespace axon;
using namespace axon::task;
using namespace std::chrono_literals;
using V = GraphValue;
using Budget = memory::MemoryBudget;
using Clock = std::chrono::steady_clock;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("graph lifetime test line " + std::to_string(at.line()));
}

// A small DAG with a scalar oracle independent of either workspace assignment.
template<class T>
struct Fixture {
    std::vector<GraphNode> nodes;
    std::vector<std::vector<T>> owned;
    std::vector<std::span<const T>> inputs;
    std::vector<T> reference;

    Fixture(Runtime& rt, std::string_view name, unsigned rows = 128) {
        std::vector<std::vector<T>> values;
        auto input = [&](unsigned m, unsigned n) {
            auto& x = owned.emplace_back(m*n);
            for (unsigned i = 0; i < x.size(); ++i)
                x[i] = T(int((i*i + 13*i + 3*owned.size()) % 17) - 8) / 32;
            inputs.emplace_back(x);
            return V::input(inputs.size()-1);
        };
        auto mul = [&](V a, V b, unsigned m, unsigned k, unsigned n) {
            auto o = numeric_options(AXON_NUMERIC_MATMUL, 8*sizeof(T), n);
            o.m = m;
            o.k = k;
            o.axon_only = 1;
            nodes.push_back({rt.prepare_numeric(o), a, b});
            auto read = [&](V v) -> std::span<const T> {
                if (v.kind == V::Kind::node) return values[v.index];
                return inputs[v.index];
            };
            auto x = read(a), y = read(b);
            std::vector<T> result(m*n);
            for (unsigned i = 0; i < m; ++i)
                for (unsigned j = 0; j < n; ++j)
                    for (unsigned p = 0; p < k; ++p)
                        result[i*n+j] += x[i*k+p]*y[p*n+j];
            values.push_back(std::move(result));
            return V::node(nodes.size()-1);
        };
        auto layer = [&](V x, unsigned k, unsigned n) {
            return mul(x, input(k,n), rows, k, n);
        };
        auto a = layer(input(rows,8),8,8);
        if (name == "chain") {
            auto b = layer(a,8,16);
            auto c = layer(b,16,24);
            auto d = layer(c,24,32);
            layer(d,32,8);
        } else if (name == "join" || name == "fragmented") {
            const unsigned width = name == "join" ? 4 : 8;
            const unsigned hidden = name == "join" ? 24 : 32;
            auto b = layer(a,8,16);
            auto c = mul(input(width,rows),a,width,rows,8);
            auto d = layer(b,16,width);
            auto e = mul(d,c,rows,width,8);
            auto f = layer(e,8,hidden);
            layer(f,hidden,8);
        } else if (name == "duplicate") {
            check(rows == 8);
            mul(a,a,8,8,8);
        } else {
            check(name == "control");
            layer(a,8,8);
        }
        reference = std::move(values.back());
    }
    void verify(std::span<const T> out) const {
        check(out.size() == reference.size());
        for (std::size_t i = 0; i < out.size(); ++i)
            check(std::abs(reference[i]-out[i]) < 256 * std::numeric_limits<T>::epsilon());
    }
};

void inspect(const GraphPlan& plan) {
    const auto layout = plan.workspace_layout();
    check(layout.reserved_bytes == plan.workspace_bytes_per_slot());
    const auto count = plan.step_count();
    check(!plan.lifetime(count-1).offset && !plan.lifetime(count-1).buffer_id());
    std::size_t peak = 0;
    for (std::size_t i = 0; i+1 < count; ++i) {
        const auto x = plan.lifetime(i);
        check(x.offset && x.last_use > i && x.last_use < count && x.buffer_id() == x.node + 1);
        check(*x.offset % memory::block_alignment == 0);
        check(*x.offset + x.bytes <= layout.reserved_bytes);
        std::size_t active = 0;
        for (std::size_t j = 0; j <= i; ++j) {
            const auto y = plan.lifetime(j);
            if (y.last_use < i) continue;
            if (j != i) check(*y.offset + y.bytes <= *x.offset || *x.offset + x.bytes <= *y.offset);
            const auto block = memory::block_alignment;
            active += (y.bytes + block - 1) / block * block;
        }
        peak = std::max(peak, active);
    }
    check(peak == layout.live_peak_bytes && peak <= layout.reserved_bytes);
    try { (void)plan.lifetime(count); check(false); } catch (const std::out_of_range&) {}
}

struct Capture {
    std::array<workload::Event, 32> events{};
    unsigned count{};
    static void write(const workload::Event& e, void* data) noexcept {
        auto& dst = *static_cast<Capture*>(data);
        if (dst.count < dst.events.size()) dst.events[dst.count++] = e;
    }
};

struct Cancel {
    workload::Scope& scope;
    std::stop_source stop;
    void acquire(workload::Buffer key, std::size_t bytes) noexcept {
        scope.acquire(key, bytes);
        if (key.id == 2) stop.request_stop();
    }
    void release(workload::Buffer key) noexcept { scope.release(key); }
};

template<class T>
void trace(const GraphPlan& plan, const Fixture<T>& f) {
    Capture capture;
    workload::Recorder rec({.capacity=32,.async=false}, Capture::write, &capture);
    std::vector<T> out(f.reference.size());
    auto ctx = context::for_timeout(5s);
    {
        workload::Scope scope(rec);
        check(plan.execute_observed<T>(ctx,f.inputs,out,scope,0,1).error().reason == status::invalid);
        const auto start = cpp_allocations.load();
        check(plan.execute_observed<T>(ctx,f.inputs,out,scope,9,11).has_value());
        check(cpp_allocations.load() == start);
        f.verify(out);
        Cancel cancel{scope,{}};
        ctx.stop = cancel.stop.get_token();
        auto result = plan.execute_observed<T>(ctx,f.inputs,out,cancel,9,12);
        if (plan.step_count() > 2) check(!result && result.error().reason == status::cancelled);
        else check(result.has_value());
    }
    const auto& summary = rec.finish();
    check(summary.dropped == 0 && capture.count == summary.recorded);
    for (unsigned version : {11,12}) {
        std::array<bool,16> alive{};
        std::size_t acquired = 0;
        for (auto& e : std::span(capture.events).first(capture.count)) {
            const auto key = e.output;
            check(key.generation == 9 && (key.version == 11 || key.version == 12));
            if (key.version != version) continue;
            check(key.id && key.id < plan.step_count());
            if (e.kind == workload::Kind::Acquire) {
                const auto x = plan.lifetime(acquired);
                check(!alive[key.id] && key.id == x.buffer_id() && e.bytes == x.bytes);
                for (std::size_t j = 0; j < acquired; ++j)
                    check(alive[j+1] == (plan.lifetime(j).last_use >= acquired));
                alive[key.id] = true;
                ++acquired;
            } else {
                check(e.kind == workload::Kind::Release && alive[key.id]);
                alive[key.id] = false;
            }
        }
        check(acquired == (version == 11 ? plan.step_count()-1 : std::min(plan.step_count()-1,std::size_t(2))));
        check(std::ranges::none_of(alive, std::identity{}));
    }
}

template<class T>
void regression(Runtime& rt, std::string_view name, unsigned rows = 128) {
    Fixture<T> f(rt,name,rows);
    auto budget = std::make_shared<Budget>(4 << 20);
    std::size_t peak{};
    {
        auto other = std::make_shared<Budget>(4 << 20);
        GraphPlan baseline(f.nodes,2,other);
        GraphPlan compact(f.nodes,2,budget,GraphLayout::compact);
        inspect(baseline);
        inspect(compact);
        const auto layout = compact.workspace_layout();
        check(layout.whole_region_bytes == baseline.workspace_bytes_per_slot());
        peak = budget->stats().peak_bytes;
        if (name == "chain" || name == "join") {
            check(layout.reserved_bytes == layout.live_peak_bytes);
            check(5*peak < 4*other->stats().peak_bytes);
        } else {
            if (name == "fragmented") check(layout.live_peak_bytes < layout.whole_region_bytes);
            check(layout.reserved_bytes == layout.whole_region_bytes);
            for (std::size_t i = 0; i < compact.step_count(); ++i)
                check(compact.lifetime(i).offset == baseline.lifetime(i).offset);
        }
        trace(compact,f);
        auto ctx = context::for_timeout(10s);
        check(compact.execute<T>(ctx,f.inputs,f.owned[0]).error().reason == status::invalid);
        auto work = [&,plan=compact] {
            std::vector<T> y(f.reference.size());
            const auto before = cpp_allocations.load();
            for (unsigned i = 0; i < 20; ++i) {
                check(plan.template execute<T>(ctx,f.inputs,y).has_value());
                f.verify(y);
            }
            check(before == cpp_allocations.load());
        };
        std::jthread other_slot(work);
        work();
    }
    check(budget->stats().reserved_bytes == 0);
    auto tight = std::make_shared<Budget>(peak);
    if (name == "chain" || name == "join") {
        try { GraphPlan too_big(f.nodes,2,tight); check(false); } catch (const std::bad_alloc&) {}
        check(tight->stats().reserved_bytes == 0);
    }
    { GraphPlan fit(f.nodes,2,tight,GraphLayout::compact); }
    auto denied = std::make_shared<Budget>(peak-1);
    try { GraphPlan too_big(f.nodes,2,denied,GraphLayout::compact); check(false); }
    catch (const std::bad_alloc&) {}
    check(denied->stats().reserved_bytes == 0);
}

using Times = std::array<std::int64_t,1025>;
std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

template<class T>
void bench(Runtime& rt, std::string_view name, unsigned first) {
    Fixture<T> f(rt,name);
    std::array<std::optional<GraphPlan>,2> plans;
    Times samples[2]{};
    std::int64_t setup[2]{};
    std::size_t peak[2]{};
    for (auto j : {first,1-first}) {
        auto budget = std::make_shared<Budget>(4 << 20);
        const auto start = Clock::now();
        plans[j].emplace(f.nodes,1,budget,j ? GraphLayout::compact : GraphLayout::whole_regions);
        setup[j] = elapsed(start);
        peak[j] = budget->stats().peak_bytes;
    }
    std::vector<T> out(f.reference.size()), other(out.size());
    auto ctx = context::for_timeout(30s);
    const auto before = cpp_allocations.load();
    for (unsigned i = 0; i < samples[0].size(); ++i) {
        const unsigned lead = first ^ (i%2);
        for (auto j : {lead,1-lead}) {
            std::ranges::fill(out,std::numeric_limits<T>::quiet_NaN());
            const auto start = Clock::now();
            const auto result = plans[j]->template execute<T>(ctx,f.inputs,out);
            samples[j][i] = elapsed(start);
            check(result.has_value());
            f.verify(out);
            if (j == lead) std::ranges::copy(out,other.begin());
            else check(out == other);
        }
    }
    check(before == cpp_allocations.load());
    for (unsigned i = 0; i < samples[0].size(); ++i) {
        const unsigned lead = first ^ (i%2);
        for (auto j : {lead,1-lead}) {
            const auto ws = plans[j]->workspace_layout();
            std::cout << name << ',' << 8*sizeof(T) << ',' << j << ',' << (lead != j)
                      << ',' << i << ',' << setup[j] << ',' << peak[j] << ',' << ws.reserved_bytes
                      << ',' << ws.live_peak_bytes << ',' << samples[j][i] << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    Runtime rt({.optimization = Optimization::manual, .numeric_only = true});
    rt.initialize();
    if (argc > 1) {
        if (std::string_view(argv[1]) != "--csv" || argc > 3 ||
            (argc == 3 && std::string_view(argv[2]) != "--reverse")) return 2;
        std::cout << "case,bits,compact,second,iteration,prepare_ns,managed_peak,workspace,live_peak,execute_ns\n";
        for (auto name : {"chain","join","control"}) {
            bench<float>(rt,name,argc == 3);
            bench<double>(rt,name,argc == 3);
        }
        return 0;
    }
    for (auto name : {"chain","join","control","fragmented"}) {
        regression<float>(rt,name);
        regression<double>(rt,name);
    }
    regression<float>(rt,"duplicate",8);
    regression<float>(rt,"chain",127);
}
