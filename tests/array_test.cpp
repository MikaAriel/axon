#include <axon/array.hpp>
#include <axon/task/graph.hpp>
#include "../src/array_selection.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
using namespace axon;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
template<class F> void rejected(F fn) {
    try { fn(); } catch (const NumericError&) { return; }
    throw std::runtime_error("operation accepted invalid arguments");
}
void selection_policy() {
    using namespace std::chrono_literals;
    using detail::DeviceFeedback;
    using detail::DeviceTiming;
    using detail::select_device;
    const DeviceTiming cpu{0,100,100}, gpu{100,600,50};
    CHECK(gpu.cost(1)==700 && gpu.cost(100)==56.5L);
    CHECK(select_device(2,cpu,gpu,1)==-1);
    CHECK(select_device(2,cpu,gpu,100)==2);
    CHECK(select_device(2,cpu,cpu,0)==-1);
    CHECK(select_device(2,cpu,{0,81,81},1,-1)==-1);
    CHECK(select_device(2,cpu,{0,80,80},1,-1)==2);
    CHECK(select_device(2,cpu,{0,124,124},1,2)==2);
    CHECK(select_device(2,cpu,{0,125,125},1,2)==-1);
    CHECK(detail::confirm_device(2,2,-2)==2);
    CHECK(detail::confirm_device(2,-1,-2)==-1);
    CHECK(detail::confirm_device(-1,2,-2)==-1);
    CHECK(detail::confirm_device(2,-1,-1)==-1);
    CHECK(detail::confirm_device(-1,2,2)==2);
    CHECK(detail::confirm_device(-1,-1,2)==-1);
    const DeviceFeedback::Clock::time_point now{};
    DeviceFeedback slow(now,100,200);
    for (auto ns : {210,220,190,230,240}) slow.observe(ns);
    CHECK(!slow.due(now+10s));
    slow.observe(250);
    CHECK(!slow.due(now+999ms) && slow.due(now+1s));
    DeviceFeedback current(now,100,100);
    for (int i=0;i<10;++i) current.observe(149);
    CHECK(!current.due(now+29s) && current.due(now+30s));
}

template<class T> void calibration_samples() {
    std::array<T,4> control{1,2,3,4}, result=control;
    const auto sample=detail::measure_device_call<T>(result,[&] {
        for (T value : result) CHECK(std::isnan(value));
        result=control;
    });
    CHECK(sample.consumed_ns>=sample.execution_ns);
    CHECK(detail::device_results_match<T>(control,result));
    std::swap(result[1],result[3]); // same checksum, wrong elements
    CHECK(!detail::device_results_match<T>(control,result));
    detail::measure_device_call<T>(result,[&] { std::copy_n(control.begin(),3,result.begin()); });
    CHECK(!detail::device_results_match<T>(control,result));
    CHECK(!detail::device_results_match<T>(result,result));
    result.back()=std::numeric_limits<T>::infinity();
    CHECK(!detail::device_results_match<T>(result,result));
    CHECK(!detail::device_results_match<T>(control,std::span(control).first(3)));
}

void calibration_guards() {
    RuntimeOptions options;
    options.numeric_only=true;
    const auto o=numeric_options(AXON_NUMERIC_RFFT,32,8);
    auto blocked=[&](const ArrayContext& c) {
        auto signal=c.empty({nullptr,0,8,1,1,32,0,-1,1});
        auto out=c.empty({nullptr,0,5,1,1,32,1,-1,1});
        try {
            c.tune(o,signal,{},out);
            throw std::logic_error("prohibited calibration succeeded");
        } catch (const NumericError& e) { CHECK(e.status==AXON_BAD_LAYOUT); }
        CHECK(out.generation()==0);
        CHECK(c.prepare(o,signal,{},out).device()==ArrayOptions::cpu);
        CHECK(c.diagnostics().find("\"cuda\":null")!=std::string::npos);
    };
    Runtime runtime(options);
    runtime.initialize();
    blocked(runtime.arrays({.device=ArrayOptions::cpu}));
    blocked(runtime.arrays({.copy_never=true}));
    options.expected_calls=30;
    options.tune_kernels=true;
    options.calibration_budget_bytes=1;
    Runtime bounded(options);
    bounded.initialize();
    auto ctx=bounded.arrays();
    auto input=ctx.empty({nullptr,0,8,1,1,32,0,-1,1});
    auto output=ctx.empty({nullptr,0,5,1,1,32,1,-1,1});
    TuningCosts cost{100,40,0};
    auto unknown=ctx.prepare_tuned(o,input,{},output,cost);
    CHECK(unknown.device()==ArrayOptions::cpu);
    CHECK(unknown.diagnostics().contains(R"("placement_evidence":"cost_estimate")"));
    CHECK(!unknown.diagnostics().contains("validation_rounds"));
    CHECK(ctx.prepare(o,input,{},output).diagnostics().contains(R"("placement_evidence":"host_default")"));
    CHECK(unknown.diagnostics().contains(R"("calibration_action":"cost_unknown")"));
    cost.transfer_ns=61;
    auto skipped=ctx.prepare_tuned(o,input,{},output,cost);
    CHECK(skipped.diagnostics().contains(R"("calibration_action":"cost_unprofitable")"));
    CHECK(skipped.diagnostics().contains(R"("estimated_net_ns":-30)"));
    CHECK(skipped.diagnostics().contains(R"("calibration_rounds":0)"));
    CHECK(!skipped.calibration_reused() && output.generation()==0);
    CHECK(ctx.diagnostics().contains(R"("cuda":null)"));
    auto explicit_cpu=o;
    explicit_cpu.provider=AXON_NUMERIC_AXON;
    rejected([&] { (void)ctx.prepare_tuned(explicit_cpu,input,{},output,cost); });
    rejected([&] { (void)ctx.prepare_tuned(o,input,{},output,cost,false,0,2); });
    rejected([&] { (void)ctx.prepare_tuned(o,input,{},input,cost); });
    cost.transfer_ns=0;
    // A profitable precheck must still respect the one-byte calibration cap.
    rejected([&] { (void)ctx.prepare_tuned(o,input,{},output,cost); });
    options.cache_only=true;
    Runtime cached(options);
    cached.initialize();
    blocked(cached.arrays());
}
void write_leases(const ArrayContext& ctx, const ArrayContext& other) {
    static_assert(!std::is_copy_constructible_v<ArrayWrite> && !std::is_copy_assignable_v<ArrayWrite>);
    static_assert(std::is_nothrow_move_constructible_v<ArrayWrite> && std::is_nothrow_move_assignable_v<ArrayWrite>);
    std::array<float,2> values{1,2};
    auto src=ctx.borrow({values.data(),sizeof(values),2,1,1,32,0,-1,0});
    auto dst=ctx.empty(src.descriptor());
    auto slice=dst.rows(1,1);
    auto fixed=ctx.constant(src);
    auto shared=ctx;
    CHECK(ctx.owns(src) && shared.owns(slice) && !other.owns(dst) && !ctx.owns({}));
    int status;
    for (auto a : {Array{},src,fixed,slice,dst.rows(0,1)})
        CHECK(!a.try_write(status) && status==AXON_BAD_LAYOUT);
    {
        auto read=slice.try_read();
        CHECK(read && !dst.try_write(status) && status==AXON_NUMERIC_BUSY);
    }
    auto write=dst.try_write(status);
    CHECK(write && status==AXON_OK && write.data()==dst.descriptor().data);
    CHECK(!dst.try_write(status) && status==AXON_NUMERIC_BUSY);
    CHECK(!slice.try_read(status) && status==AXON_NUMERIC_BUSY);
    CHECK(dst.try_host_view().empty() && slice.try_host_view().empty());
    rejected([&]{ctx.copy(src,dst);});
    auto moved=std::move(write);
    write.commit();
    CHECK(!write && !write.data() && !dst.try_read() && dst.generation()==0);
    auto* p=static_cast<float*>(moved.data());
    p[0]=3;
    p[1]=4;
    moved.commit();
    moved.commit();
    CHECK(!moved && !moved.data() && slice.generation()==1);
    CHECK(slice.try_read() && *static_cast<float*>(slice.descriptor().data)==4);

    // A failed external operation makes even untouched rows unreadable.
    {
        auto failed=dst.try_write(status);
        CHECK(failed);
        *static_cast<float*>(failed.data())=-1;
    }
    CHECK(dst.generation()==1 && !slice.try_read(status) && status==AXON_BAD_LAYOUT);
    CHECK(dst.try_host_view().empty());
    rejected([&]{ctx.copy(src.rows(1,1),slice);});
    auto repair=dst.try_write(status);
    CHECK(repair && status==AXON_OK);
    auto second=ctx.empty(src.descriptor());
    auto assigned=second.try_write(status);
    assigned=std::move(repair);
    CHECK(assigned && !repair && !second.try_read(status) && status==AXON_BAD_LAYOUT);
    std::copy(values.begin(),values.end(),static_cast<float*>(assigned.data()));
    assigned.commit();
    CHECK(dst.try_read() && dst.generation()==2);
    ctx.copy(dst,second);
    CHECK(second.try_read() && second.generation()==1);

    // A lease keeps borrowed memory alive when the original handle goes away.
    auto owner=std::make_shared<float>(0);
    std::weak_ptr<float> weak=owner;
    auto lease=ctx.borrow({owner.get(),sizeof(float),1,1,1,32,0,-1,1},owner).try_write(status);
    owner.reset();
    CHECK(lease && !weak.expired());
    *static_cast<float*>(lease.data())=1;
    lease.commit();
    CHECK(weak.expired());
}

template<class R> concept CanBorrowHost = requires(const ArrayContext& ctx, R&& r) {
    ctx.borrow_host(std::forward<R>(r));
};
template<class R> concept CanViewMatrix = requires(R&& r) {
    math::matrix(std::forward<R>(r), 1);
};
static_assert(!CanBorrowHost<std::vector<float>> && !CanViewMatrix<std::vector<float>>);
static_assert(!CanBorrowHost<std::array<double,2>> && !CanViewMatrix<std::array<double,2>>);
static_assert(!CanBorrowHost<std::vector<int>&> && !CanViewMatrix<volatile float(&)[2]>);

template<class T> void host_arrays(const ArrayContext& ctx) {
    const std::vector<T> weights{1,2,3,4,5,6};
    const T x[]{1,2,3};
    std::array<T,2> y{};
    auto a=ctx.borrow_host(weights,3);
    auto in=ctx.borrow_host(std::span{x});
    auto out=ctx.borrow_host(y);
    const auto& d=a.descriptor();
    CHECK(d.data==weights.data() && d.rows==2 && d.columns==3 && d.stride==3);
    CHECK(d.precision==sizeof(T)*8 && !d.writable && !in.descriptor().writable);
    CHECK(out.descriptor().writable && out.descriptor().columns==1);
    int status;
    CHECK(!a.try_write(status) && status==AXON_BAD_LAYOUT);
    ctx.prepare_gemv(a,in,out).execute(a,in,out);
    CHECK(y[0]==14 && y[1]==32 && out.generation()==1);
    auto owned=ctx.empty_host<T>(2,3);
    ctx.copy(a,owned);
    CHECK(owned.try_host_view().size()==weights.size()*sizeof(T) && owned.generation()==1);
    rejected([&]{ ctx.copy(owned,a); });
    rejected([&]{ (void)ctx.empty_host<T>(SIZE_MAX,2); });
    try { (void)ctx.borrow_host(weights,4); CHECK(false); }
    catch (const std::invalid_argument&) {}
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
    {
        // A², A³, A³x, A⁴x. The third result can use the expired A² buffer.
        auto mm=gemv;
        mm.n=2;
        std::array<task::ArrayNode,4> mixed{{
            {mm,V::input(0),V::input(0)}, {mm,V::node(0),V::input(0)},
            {gemv,V::node(1),V::input(1)}, {gemv,V::input(0),V::node(2)}}};
        task::ArrayGraphPlan folded(ctx,mixed,inputs,out,2);
        CHECK(folded.intermediate_bytes_per_slot()==8*sizeof(T));
        CHECK(folded.diagnostics().find("\"intermediate_reshapes\":1")!=std::string::npos);
        for (int i=0;i<4;++i) {
            CHECK(folded.try_execute(inputs,out)==AXON_OK);
            CHECK(y==expected);
        }
    }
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
    selection_policy();
    calibration_samples<float>();
    calibration_samples<double>();
    calibration_guards();
    auto budget=std::make_shared<memory::MemoryBudget>(1024*1024);
    RuntimeOptions options;
    options.numeric_only=true;
    options.calibration_budget_bytes=0;
    options.managed_budget=budget;
    Runtime rt(options);
    rt.initialize();
    auto ctx=rt.arrays();
    auto baseline=budget->stats().reserved_bytes;
    write_leases(ctx,rt.arrays());
    host_arrays<float>(ctx);
    host_arrays<double>(ctx);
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
