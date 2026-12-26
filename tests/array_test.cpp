#include <axon/array.hpp>
#include <axon/task/graph.hpp>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace axon;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
template<class F> void rejected(F fn) {
    try { fn(); } catch (const NumericError&) { return; }
    throw std::runtime_error("operation accepted invalid arguments");
}
template<class T> void exercise(ArrayContext& ctx) {
    constexpr auto bits = 8 * sizeof(T);
    std::array<T,6> data{1,2,0,3,4,0};
    std::array<T,2> x{2,3}, y{};
    auto a = ctx.borrow({data.data(),sizeof(data),2,2,3,bits,0,-1,0});
    auto in = ctx.borrow({x.data(),sizeof(x),2,1,1,bits,0,-1,0});
    auto out = ctx.borrow({y.data(),sizeof(y),2,1,1,bits,0,-1,1});
    auto fixed = ctx.constant(a);
    auto plan = ctx.prepare_gemv(fixed,in,out);
    data.fill(0);
    for(int i=0;i<10;++i) {
        CHECK(plan.try_execute(fixed,in,out)==AXON_OK);
        CHECK(y[0]==8 && y[1]==18);
    }
    CHECK(out.generation()==10 && fixed.immutable());
    auto slice = out.rows(1,1);
    {
        auto lease = slice.try_read();
        CHECK(lease && lease.bytes().size()==sizeof(T));
        CHECK(plan.try_execute(fixed,in,out)==AXON_NUMERIC_BUSY);
        CHECK(out.generation()==10);
    }
    ctx.copy(in.rows(0,1),slice);
    CHECK(out.generation()==11 && y[1]==2);
    rejected([&] { (void)out.rows(1,2); });
    rejected([&] { ctx.copy(a,fixed); });
    rejected([&] { plan.execute(a,in,out); });
    auto alias = ctx.borrow({x.data(),sizeof(x),2,1,1,bits,0,-1,1});
    rejected([&] { plan.execute(fixed,in,alias); });
    CHECK(x[0]==2 && x[1]==3);
    auto product=ctx.gemv(fixed,in);
    CHECK(product.try_host_view().size()==sizeof(y));
    auto matrix=ctx.matmul(fixed,fixed);
    auto* m=static_cast<T*>(matrix.descriptor().data);
    CHECK(m[0]==7 && m[3]==22);
    std::array<T,8> real{1,2,3,4,5,6,7,8};
    auto source=ctx.borrow({real.data(),sizeof(real),real.size(),1,1,bits,0,-1,0});
    auto forward=ctx.transform(AXON_NUMERIC_RFFT,source,8);
    auto reverse=ctx.transform(AXON_NUMERIC_IRFFT,forward,8);
    for(unsigned i=0;i<8;++i)
        CHECK(std::abs(static_cast<T*>(reverse.descriptor().data)[i]-real[i])<1.e-4);
    CHECK(plan.diagnostics().find("\"calls\":10")!=std::string::npos);
    using V=task::GraphValue;
    auto gemv=numeric_options(AXON_NUMERIC_MATMUL,bits,1);
    gemv.m=gemv.k=2;
    std::array<Array,2> inputs{fixed,in};
    std::array<task::ArrayNode,4> nodes{{
        {gemv,V::input(0),V::input(1)}, {gemv,V::input(0),V::node(0)},
        {gemv,V::input(0),V::node(1)}, {gemv,V::input(0),V::node(2)}}};
    task::ArrayGraphPlan graph(ctx,nodes,inputs,out,2);
    CHECK(graph.intermediate_bytes_per_slot()==2*sizeof(y));
    CHECK(graph.try_execute(inputs,out)==AXON_OK);
    auto expected=x;
    for(int i=0;i<4;++i)
        expected={expected[0]+2*expected[1],3*expected[0]+4*expected[1]};
    CHECK(y==expected);
    CHECK(graph.try_execute(inputs,alias)==AXON_ALIAS);
    auto incomplete=inputs;
    incomplete[1]=Array{};
    const auto generation=out.generation();
    CHECK(graph.try_execute(incomplete,out)==AXON_BAD_LAYOUT);
    CHECK(out.generation()==generation && y==expected);
    CHECK(graph.try_execute(inputs,out)==AXON_OK);
    auto budget=ctx.managed_budget();
    auto before=budget->stats();
    {
        auto hold=budget->reserve(before.limit_bytes-before.reserved_bytes-128);
        try {
            task::ArrayGraphPlan too_large(ctx,nodes,inputs,out);
            throw std::logic_error("metadata escaped budget");
        } catch (const std::bad_alloc&) {}
    }
    CHECK(budget->stats().reserved_bytes==before.reserved_bytes);
    nodes[1].b=V::node(2);
    try {
        task::ArrayGraphPlan cycle(ctx,nodes,inputs,out);
        throw std::logic_error("cycle accepted");
    } catch (const std::invalid_argument&) {}
}
int main() try {
    auto budget=std::make_shared<memory::MemoryBudget>(1024*1024);
    RuntimeOptions options;
    options.numeric_only=true;
    options.calibration_budget_bytes=0;
    options.managed_budget=budget;
    Runtime rt(options);
    rt.initialize();
    auto ctx=rt.arrays();
    auto baseline=budget->stats().reserved_bytes;
    exercise<float>(ctx);
    exercise<double>(ctx);
    CHECK(budget->stats().reserved_bytes==baseline);
    rejected([&] { (void)ctx.empty({nullptr,0,UINT64_MAX,1,1,32,0,-1,0}); });
    rejected([&] { (void)ctx.borrow({nullptr,8,1,1,1,64,0,-1,0}); });
    auto strict=rt.arrays({.device=-1,.copy_never=true});
    auto v=strict.empty({nullptr,0,8,1,1,32,0,-1,1});
    rejected([&] { (void)strict.constant(v); });
    rejected([&] { (void)ctx.constant(v); });
    const auto reserved=budget->stats().reserved_bytes;
    try {
        (void)ctx.empty({nullptr,0,1024*1024,1,1,64,0,-1,1});
        return 2;
    } catch (const std::bad_alloc&) {}
    CHECK(reserved==budget->stats().reserved_bytes);
    return 0;
} catch(const std::exception& ex) { std::cerr<<ex.what()<<'\n'; return 1; }
