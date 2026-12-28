#include <axon/adaptive_select.hpp>
#include <axon/heterogeneous.hpp>
#include <axon/workload_trace.hpp>
#include <array>
#include <atomic>
#include <iostream>
#include <source_location>
#include <sstream>
#include <thread>

#define AXON_PERIODIC_THREAD_ALLOCATIONS
#include "periodic_allocations.hpp"

namespace {
using namespace axon::hetero;
using namespace axon::workload;
using namespace std;

void check(bool ok,source_location at=source_location::current()) {
    if (!ok) throw runtime_error("workload trace line "+to_string(at.line()));
}

void rejects(auto fn) {
    try { fn(); } catch (const exception&) { return; }
    check(false);
}

struct Events {
    array<Event,16> events{};
    uint64_t size{};
    static void append(const Event& e,void* ptr) noexcept {
        auto& capture=*static_cast<Events*>(ptr);
        if (capture.size<capture.events.size()) capture.events[capture.size]=e;
        ++capture.size;
    }
};

void actual(RowPlan& plan) {
    Events capture;
    Recorder trace({.capacity=16,.async=false},Events::append,&capture);
    const auto key=plan.weights(Shard::cpu).key;
    const Buffer input{1,2,3},output{2,3,4};
    array<float,3> x{1,99,2};
    array<float,1> y{};
    plan.execute<float>(x,y,2); // disabled
    check(y[0]==5);
    {
        Scope watch(trace);
        watch.context({.op=27,.input=input,.output=output,.queue_ns=40,.deadline_ns=39,.correlation=22});
        watch.acquire(input,8);
        plan.execute<float>(x,y,2);
        plan.execute<float>(x,y,2);
        array<float,1> replacement{4};
        auto next=plan.update_weights(Shard::cpu,key,4,as_bytes(span(replacement)));
        check(next.version==key.version+1);
        rejects([&]{ plan.update_weights(Shard::cpu,key,4,as_bytes(span(replacement))); });
        rejects([&]{ plan.execute<float>(x,y); });
        auto buf=plan.buffer<float>(false);
        buf[0]=1; buf[1]=2;
        plan.execute_bound();
        check(plan.buffer<float>(true)[0]==9);
        watch.release(input);
    }
    check(!capture.size);
    const auto& s=trace.finish();
    check(s.seen==8 && s.sampled==8 && s.recorded==8 && !s.dropped);
    check(s.failed==2 && s.misses==6);
    check(s.operations[0].op==27 && s.operations[0].calls==6 && s.operations[0].failed==2);
    check(capture.size==8);
    const auto& r=capture.events;
    check(r[0].kind==Kind::Acquire && r[0].bytes==8 && r[7].kind==Kind::Release);
    check(r[1].op==27 && r[1].input.id==1 && r[1].output.id==2 && r[1].local==8);
    check(r[1].input.generation==3 && r[1].output.version==3 && r[1].begin_ns<=r[1].end_ns);
    check(r[1].bits==32 && r[1].rows==1 && r[1].columns==1 && r[1].inner==2);
    check(r[1].cpu_rows==1 && r[1].gpu_rows==0 && r[1].stride==2 && r[1].device==-1);
    check(r[1].cpu_weights.id==key.id && r[1].cpu_weights.version==key.version && !r[1].gpu_weights.id);
    check(r[3].kind==Kind::Patch && r[3].cpu_weights.version==key.version+1 && r[3].offset==4 && r[3].bytes==4);
    check(r[4].failed && r[5].failed && r[6].bound && r[6].cpu_weights.version==key.version+1);
    check(s.buffers[0].reads==3 && s.buffers[0].reused_reads==2 && s.buffers[0].releases==1);
    check(s.buffers[2].weight && s.buffers[2].reused_reads==1 && s.buffers[2].writes==1);
    ostringstream json;
    write_json(json,r[1]);
    check(json.str().contains("\"correlation\":22") && json.str().contains("\"kind\":1"));
    check(!json.str().contains("0x") && json.str().ends_with("}\n"));
    check(&trace.finish()==&s);
    rejects([&]{Scope late(trace);});
}

void bounded(RowPlan& plan) {
    for (auto capacity:{0U,1U,3U,131072U}) rejects([&]{ Recorder rec({capacity}); });
    rejects([]{Recorder rec({.sample_every=0});});
    rejects([]{Recorder rec({.sample_every=3,.phase=3});});
    Events output;
    Recorder rec({.capacity=2,.sample_every=4,.async=false,.phase=2},Events::append,&output);
    {
        Scope active(rec);
        for (int i=0;i<20;++i) plan.execute_bound();
    }
    const auto& s=rec.finish();
    check(s.seen==20 && s.sampled==5 && s.dropped==3 && s.recorded==2);
    check(output.events[0].sequence==3 && output.events[1].sequence==7);
    Recorder full({.capacity=256,.async=false});
    {
        Scope watcher(full);
        auto count=cpp_allocations.load();
        for (unsigned i=1;i<=200;++i) {
            watcher.context({.op=i,.input={i,1},.output={i+1,1}});
            plan.execute_bound();
        }
        check(cpp_allocations.load()==count);
    }
    const auto& stats=full.finish();
    check(stats.recorded==200 && stats.op_overflow==136 && stats.buffer_overflow>0);
}

struct Ordered {
    uint64_t count{},last{};
    bool valid{true};
    static void append(const Event& e,void* ptr) noexcept {
        auto& s=*static_cast<Ordered*>(ptr);
        ++s.count;
        if (e.sequence<=s.last || e.sequence!=e.op) s.valid=false;
        s.last=e.sequence;
    }
};

void concurrent(RowPlan& plan) {
    Ordered output;
    Recorder rec({.capacity=32},Ordered::append,&output);
    {
        Scope active(rec);
        rejects([&]{rec.finish();});
        rejects([&]{Scope nested(rec);});
        thread other([&]{
            rejects([&]{Scope competing(rec);});
            plan.execute_bound(); // TLS does not leak to other threads
        });
        other.join();
        auto count=cpp_allocations.load();
        for (unsigned i=1;i<=32768;++i) {
            active.context({.op=i});
            plan.execute_bound();
        }
        check(cpp_allocations.load()==count);
    }
    const auto& s=rec.finish();
    check(s.seen==32768 && s.sampled==s.recorded+s.dropped && s.recorded==output.count);
    check(s.recorded>=32 && output.valid);
    Events lifetime;
    {
        auto owner=make_unique<Recorder>(Options{},Events::append,&lifetime);
        Scope scope(*owner);
        owner.reset();
        plan.execute_bound();
    }
    check(lifetime.size==1);
}
// Synthetic policy receipts only. No GPU is required for the selector.
void policy() {
    const Tuning opt{{1024,1u<<20,1024,2u<<20},65536,100,0,true,false};
    auto make=[](Route route,Placement p,Storage s,uint64_t p50,uint64_t p99) {
        return Measured{route,{8,4,2,32},{p,p50,p99,0,s},100,0,0,{},true,true,true};
    };
    const auto base=make(Route::cpu,{8},{224,0,0,224},100,150);
    const auto dma=make(Route::dma,{0},{224,224,224,448},80,125);
    const auto mapped=make(Route::mapped,{0,Exchange::mapped},{224,128,224,352},85,110);
    auto gdr=make(Route::gdr,{0,Exchange::gdr},{224,131263,224,131487},70,105);
    gdr.bar_bytes=65536;
    auto split=make(Route::split,{4},{224,128,160,352},65,100);
    auto proposed=[&](Measured c,Tuning settings) {
        const array samples{base,c};
        return axon::hetero::select(samples,settings);
    };
    check(!axon::hetero::select({},opt));
    check(proposed(dma,opt)==1 && proposed(mapped,opt)==1 && proposed(gdr,opt)==1);
    check(proposed(split,opt)==1);
    for (auto route:{Route::pinned,Route::reuse,Route::lt}) {
        auto alternative=dma;
        alternative.route=route;
        alternative.observed.placement.lt=route==Route::lt;
        check(proposed(alternative,opt)==1);
    }
    const auto calls=cpp_allocations.load();
    const array candidates{base,dma,mapped,gdr,split};
    check(axon::hetero::select(candidates,opt)==4);
    check(cpp_allocations.load()==calls);
    auto veto=[&](auto change) {
        auto candidate=dma;
        change(candidate);
        check(proposed(candidate,opt)==0);
    };
    veto([](auto& c){ c.available=false; });
    veto([](auto& c){ c.correct=false; });
    veto([](auto& c){ c.ordered=false; });
    veto([](auto& c){ c.n=99; });
    veto([](auto& c){ c.misses=1; });
    veto([](auto& c){ c.observed.p99_ns=151; });
    veto([](auto& c){ c.observed.placement.cpu_provider=999; });
    auto costly=base;
    costly.tail.cpu_ns=500;
    auto equal=dma;
    equal.observed.p99_ns=140;
    equal.observed.setup_ns=1000;
    check(axon::hetero::select(array{costly,equal},opt)==0);
    veto([](auto& c){ c.observed.p50_ns=101; });
    veto([](auto& c){ c.observed.setup_ns=2001; });
    veto([](auto& c){ c.tail={0,50,50,0,51,0}; });
    veto([](auto& c){ c.tail={0,INT64_MAX,50,0,0,0}; });
    veto([](auto& c){ c.route=Route::gdr; });
    veto([](auto& c){ c.route=static_cast<Route>(91); });
    veto([](auto& c){ c.shape.rows=4; });
    veto([](auto& c){ c.shape.bits=16; });
    veto([](auto& c){ c.observed.memory.physical=0; });
    veto([](auto& c){ c.observed.memory.host=SIZE_MAX; });
    veto([](auto& c){ c.observed.memory.pinned=0; });
    auto block=[&](auto change) {
        auto limits=opt;
        change(limits);
        check(proposed(dma,limits)==0);
    };
    block([](auto& f){ f.tune=false; });
    block([](auto& f){ f.realtime=true; });
    block([](auto& f){ f.calls=0; });
    block([](auto& f){ f.limits.device_bytes=223; });
    block([](auto& f){ f.limits.pinned_bytes=223; });
    block([](auto& f){ f.limits.physical_bytes=447; });
    block([](auto& f){ f.deadline_ns=124; });
    block([](auto& f){ f.limits.cpu_bytes=SIZE_MAX; });
    auto limits=opt;
    limits.bar_bytes=65535;
    check(proposed(gdr,limits)==0);
    limits.limits.cpu_bytes=32;
    check(!proposed(dma,limits));
    array<Measured,18> excessive{};
    excessive[0]=base; excessive[1]=dma;
    check(axon::hetero::select(excessive,opt)==0);
    check(axon::hetero::select(array{base,dma,dma},opt)==0);
    split.tail={70,80,50,10,60,5}; // 155 ns exceeds baseline
    check(proposed(split,opt)==0);
    split.tail.overlap_ns=66;
    check(proposed(split,opt)==1); // 149 ns including the verified overlap
    // Exact amortization when cost*calls would overflow uint64_t.
    auto adjusted=dma;
    adjusted.observed.setup_ns=INT64_MAX;
    limits=opt;
    limits.calls=INT64_MAX;
    check(proposed(adjusted,limits)==1);
    limits.calls=1;
    check(proposed(adjusted,limits)==0);
}

} // namespace

int main() {
    RowEngine engine;
    array<float,2> weights{1,2};
    RowPlan plan(engine,{1,2,1,32},{1},as_bytes(span(weights)));
    policy();
    actual(plan);
    bounded(plan);
    concurrent(plan);
    cout<<"AXON workload trace checks passed\n";
}
