#include <axon/task/graph.hpp>
#include <axon/runtime.hpp>
#if defined(AXON_HAS_LOCAL)
#include <axon/net/local.hpp>
#elif defined(AXON_HAS_BULK)
#include <axon/net/peer.hpp>
#endif
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <source_location>
#include <thread>

using namespace axon;
using namespace axon::task;
using namespace std::chrono_literals;
using V = GraphValue;
void require(bool ok, std::source_location l = std::source_location::current()) {
    if (!ok) throw std::runtime_error("graph test line " + std::to_string(l.line()));
}
void rejects(auto f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    require(false);
}
int main() {
    auto budget = std::make_shared<memory::MemoryBudget>(65536);
    Runtime rt({.optimization = Optimization::manual, .managed_budget = budget, .numeric_only = true});
    rt.initialize();
    auto shape = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    shape.m = shape.k = 2;
    shape.axon_only = 1;
    const auto mul = rt.prepare_numeric(shape);
    shape.n = 2;
    const auto square = rt.prepare_numeric(shape);
    const GraphNode first{mul, V::input(0), V::input(1)};
    auto remaining = budget->stats().reserved_bytes;
    {
        GraphPlan single({first}, 1, budget);
        require(single.workspace_bytes_per_slot() == 0 && single.output_bytes() == 8);
        GraphPlan chain({{mul,V::input(0),V::node(3)}, first,
                         {mul,V::input(0),V::node(1)}, {mul,V::input(0),V::node(2)}}, 2, budget);
        require(chain.workspace_bytes_per_slot() == 128 && chain.input_counts().size() == 2);
        require(chain.input_counts()[0] == 4 && chain.input_counts()[1] == 2);
        std::array<float,4> a{1,1,0,1};
        std::array<float,2> x{1,2}, out{};
        using Input = std::span<const float>;
        std::array<Input,2> inputs{a,x};
        const auto ctx = context::for_timeout(10s);
        require(single.execute<float>(ctx, inputs, out).has_value() && out[0] == 3);
        require(chain.execute<float>(ctx, inputs, out).has_value() && out[0] == 9 && out[1] == 2);
        require(chain.execute<float>(ctx, inputs, x).error().reason == status::invalid);
        require(chain.execute<float>(ctx, inputs, a).error().reason == status::invalid);
        require(chain.execute<float>({}, inputs, out).error().reason == status::expired);
        std::stop_source stopped;
        stopped.request_stop();
        require(chain.execute<float>({ctx.deadline, stopped.get_token()},inputs,out).error().reason == status::cancelled);
        inputs[1] = std::span(x).first(1);
        require(!chain.execute<float>(ctx, inputs, out));
        inputs[1] = x;
        auto work = [&, copy = chain] {
            for (unsigned i = 0; i < 200; ++i) {
                std::array<float,2> y{};
                require(copy.execute<float>(ctx, inputs, y).has_value() && y[0] == 9 && y[1] == 2);
            }
        };
        std::jthread t(work);
        work();
        t.join();
        // Both branches read node 0. Its storage cannot be overwritten by node 1.
        GraphPlan fork({{square,V::input(0),V::input(0)}, {square,V::node(0),V::input(0)},
                        {square,V::node(0),V::node(1)}}, 1, budget);
        std::array<float,4> z{};
        require(fork.execute<float>(ctx, std::span(inputs).first(1), z).has_value() && z[1] == 5);
        rejects([&] { GraphPlan bad({{mul,V::input(0),V::node(0)}}, 1, budget); });
        rejects([&] { GraphPlan bad({{mul,V::input(0),V::node(5)}}, 1, budget); });
        rejects([&] { GraphPlan bad({first,first}, 1, budget); });
        rejects([&] { GraphPlan bad({first,{mul,V::node(0),V::input(1)}}, 1, budget); });
        rejects([&] { GraphPlan bad({first}, 0, budget); });
        auto tiny = std::make_shared<memory::MemoryBudget>(1);
        try { GraphPlan bad({first}, 1, tiny); require(false); } catch (const std::bad_alloc&) {}
        require(tiny->stats().reserved_bytes == 0);
#if defined(AXON_HAS_LOCAL) || defined(AXON_HAS_BULK)
        Runtime sender({.optimization = Optimization::manual, .memory_budget = 64, .frame_bytes = 8,
                        .workload = Workload::thread, .pool_policy = PoolPolicy::required, .managed_budget = budget});
        sender.initialize();
#ifdef AXON_HAS_LOCAL
        using Worker = bulk::LocalPeer;
#else
        using Worker = bulk::Peer;
#endif
        Worker peer(sender.thread_config("graph"), [](context, bulk::Bytes b) {
            float value{};
            std::memcpy(&value,b.data(),sizeof(value));
            return static_cast<std::uint64_t>(value);
        });
        auto frame = chain.prepare_frame<float>(peer, ctx, inputs);
        require(frame && peer.ask(ctx, std::move(*frame)).value().get().value().reply == 9);
#endif
    }
    require(budget->stats().reserved_bytes == remaining);
    auto spec = numeric_options(AXON_NUMERIC_RFFT, 64, 16);
    const auto forward = rt.prepare_numeric(spec);
    spec.op = AXON_NUMERIC_IRFFT;
    GraphPlan fft({{forward,V::input(0)}, {rt.prepare_numeric(spec),V::node(0)}}, 1, budget);
    std::array<double,16> signal{1,3,5,7}, result{};
    std::array<std::span<const double>,1> inputs{signal};
    require(fft.execute<double>(context::for_timeout(2s), inputs, result).has_value());
    for (unsigned i = 0; i < signal.size(); ++i) require(std::abs(signal[i]-result[i]) < 1e-10);
}
