#include <axon/heterogeneous.hpp>
#include <algorithm>
#include <axon/numeric.hpp>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <source_location>
#include <thread>
#include <vector>

namespace {
using namespace axon::hetero;
void check(bool ok, std::source_location loc=std::source_location::current()) {
    if (!ok) throw std::runtime_error("row check failed at "+std::to_string(loc.line()));
}
template<class F> void reject(F fn) {
    try { fn(); } catch (const std::exception&) { return; }
    check(false);
}
template<class T> auto bytes(const std::vector<T>& v) { return std::as_bytes(std::span(v)); }

template<class T>
void accuracy(RowEngine& e, Product s, Placement p) {
    const auto [m,k,n,bits]=s;
    const auto stride=n+3;
    std::vector<T> w(m*k), x((k-1)*stride+n+1), out(m*n+1), ref(m*n);
    std::mt19937 gen(37);
    auto next=[&]{return T(int(gen()%129)-64)/T(32);};
    for(auto& v:w) v=next();
    for(auto& v:x) v=next();
    // Balanced products near opposite exponent extremes remain finite.
    w[0]=std::ldexp(T(1),bits==32 ? 92:800);
    for(size_t j=0;j<n;++j) x[1+j]=T(-1)/w[0];
    for(size_t i=0;i<m;++i) for(size_t j=0;j<n;++j) {
        long double v{};
        for(size_t z=0;z<k;++z) v+=static_cast<long double>(w[i*k+z])*x[1+z*stride+j];
        ref[i*n+j]=T(v);
    }
    RowPlan plan(e,s,p,bytes(w));
    const auto g=m-p.cpu_rows;
    check(plan.storage().weight_upload==g*k*sizeof(T));
    std::fill(w.begin(),w.end(),T(0));
    auto input=std::span(x).subspan(1);
    auto output=std::span(out).subspan(1);
    auto check_value=[&](auto y) {
        for(size_t i=0;i<ref.size();++i)
            check(std::abs(y[i]-ref[i]) <= (bits==32?2e-5:2e-12)*(1+std::abs(ref[i])));
    };
    for(int repeat=0;repeat<3;++repeat) {
        const auto r=plan.execute<T>(input,output,stride,true);
        check_value(output);
        check(r.fences==!!g && r.h2d<=k*n*sizeof(T) && r.d2h<=g*n*sizeof(T));
        if (plan.actual().exchange==Exchange::mapped) check(r.mapped==(k+g)*n*sizeof(T));
        if (plan.actual().exchange==Exchange::gdr) check(r.gdr==k*n*sizeof(T));
    }
    auto in=plan.buffer<T>(false);
    for(size_t i=0;i<k;++i) std::copy_n(input.data()+i*stride,n,in.data()+i*n);
    check(!plan.execute_bound().local);
    check_value(plan.buffer<T>(true));
    reject([&]{ plan.execute<T>(input,output,1); });
    reject([&]{ plan.execute<T>(input,output.first(m*n-1),stride); });
    reject([&]{ plan.execute<T>(input,output,SIZE_MAX); });
    reject([&]{ plan.execute<T>(in,output); });
    std::vector<T> alias(k*n+m*n);
    reject([&]{ plan.execute<T>(std::span(alias).first(k*n),std::span(alias).subspan(k*n-1,m*n)); });
    reject([&]{ plan.buffer<std::conditional_t<sizeof(T)==4,double,float>>(false); });
    plan.execute_bound();
    check_value(plan.buffer<T>(true));
}

void patch_weights(RowEngine& e,bool gpu) {
    std::vector<float> w(24,1), patch{3,4}, x(4,1), y(6);
    RowPlan p(e,{6,4,1,32},{gpu ? 3u:6u},bytes(w));
    const auto part=gpu ? Shard::gpu:Shard::cpu;
    const auto before=p.weights(part);
    const auto sent=p.weight_stats(part).h2d_bytes;
    check(sent==(gpu ? 48u:0u));
    const auto next=p.update_weights(part,before.key,sizeof(float),bytes(patch));
    check(next.version==before.key.version+1);
    check(p.weights(part).dirty_bytes==(gpu ? 8u:0u));
    reject([&]{ p.update_weights(part,before.key,0,bytes(patch)); });
    reject([&]{ p.update_weights(part,next,before.bytes-4,bytes(patch)); });
    reject([&]{ p.update_weights(gpu ? Shard::cpu:Shard::gpu,next,0,bytes(patch)); });
    for(int i=0;i<3;++i) {
        p.execute<float>(x,y);
        check(y==std::vector<float>({9,4,4,4,4,4}));
        check(p.weight_stats(part).h2d_bytes==sent+(gpu ? 8u:0u));
        check(!p.weights(part).dirty_bytes);
    }
}
void concurrency(RowEngine& e,bool gpu) {
    constexpr size_t m=32768,k=16;
    std::vector<float> w(m*k,1);
    RowPlan p(e,{m,k,1,32},{gpu ? m/2:m,Exchange::dma,Schedule::worker},bytes(w));
    std::atomic<int> completed{},busy{};
    std::barrier ready(2);
    auto call=[&] {
        std::vector<float> x(k,1),y(m);
        for(int j=0;j<48;++j) {
            ready.arrive_and_wait();
            try {
                p.execute<float>(x,y);
                check(y[0]==k && y.back()==k);
                ++completed;
            } catch(const axon::NumericError& error) {
                check(error.status==AXON_NUMERIC_BUSY);
                ++busy;
            }
        }
    };
    std::thread other(call);
    call();
    other.join();
    check(completed>=48 && completed+busy==96);
    std::cout<<"completed="<<completed<<" busy="<<busy<<'\n';
}

void policies() {
    std::array<Observation,3> all{{{{6},105,110,2,{.host=4,.physical=4}},
                                   {{0},100,150,6,{.device=9,.physical=9}},
                                   {{3},70,100,200,{.host=2,.device=4,.physical=6}}}};
    check(select(all,{},1000)==2);
    check(select(all,{},1)==0);
    check(select(all,{.physical_bytes=5},1000)==0);
    all[2].p99_ns=111;
    check(select(all,{},1000)==0);
    reject([&]{select(all,{.physical_bytes=1},1000);});
    reject([&]{select(all,{},0);});
    // A cheaper, tail-regressing split must not hide another valid split.
    auto choices=all;
    choices[1]={{3},80,105,0,{.host=2,.device=4,.physical=6}};
    check(select(choices,{},1000)==1);
    choices[1].memory.physical=1;
    check(select(choices,{},1000)==0);
    choices[1].memory={.host=2,.device=4,.pinned=3,.physical=6};
    check(select(choices,{},1000)==0);
    choices[1].memory={.host=SIZE_MAX,.device=1,.physical=0};
    check(select(choices,{},1000)==0);
    RowEngine tiny({.limits={.physical_bytes=8}});
    std::vector<float> w(12,2);
    reject([&]{RowPlan p(tiny,{3,4,1,32},{3},bytes(w));});
    reject([&]{RowPlan p(tiny,{SIZE_MAX,4,1,32},{0},bytes(w));});
    reject([&]{RowPlan p(tiny,{3,4,1,16},{3},bytes(w));});
    reject([&]{RowPlan p(tiny,{3,4,1,32},{4},bytes(w));});
    reject([&]{RowPlan p(tiny,{3,4,1,32},{0},bytes(w));});
    RowPlan independent(RowEngine{}, {3,4,1,32},{.cpu_rows=3,.cpu_provider=AXON_NUMERIC_AXON},bytes(w));
    independent.execute_bound();
}
} // namespace
int main(int argc,char** argv) try {
    const bool gpu=argc==2 && std::string_view(argv[1])=="--gpu";
    if(argc!=1 && !gpu) return 2;
    policies();
    RowEngine engine({.device=gpu?0:-1,.allow_mapped=true,.bar_bytes=65536});
    for(unsigned n:{1u,3u,7u,16u}) {
        for(size_t rows : (gpu?std::vector<size_t>{0,1,6,10,11}:std::vector<size_t>{11})) {
            accuracy<float>(engine,{11,13,n,32},{rows});
            accuracy<double>(engine,{11,13,n,64},{rows,Exchange::mapped,Schedule::worker});
        }
    }
    if(gpu) {
        accuracy<float>(engine,{7,31,2,32},{2,Exchange::gdr});
        accuracy<float>(engine,{19,7,4,32},{4,Exchange::dma,Schedule::serial,true});
        std::vector<float> w(77);
        RowPlan first(engine,{7,11,1,32},{0,Exchange::gdr},bytes(w));
        RowPlan second(engine,{7,11,1,32},{0,Exchange::gdr},bytes(w));
        check(second.actual().exchange==Exchange::dma);
        auto x=second.buffer<float>(false);
        std::fill(x.begin(),x.end(),1.0f);
        check(second.execute_bound().h2d==11*sizeof(float));
        RowEngine tiny({.device=0,.limits={.device_bytes=8}});
        reject([&]{RowPlan p(tiny,{7,11,1,32},{0},bytes(w));});
    }
    patch_weights(engine,gpu);
    concurrency(engine,gpu);
    std::cout<<"row product checks passed\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 1;
}
