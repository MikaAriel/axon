// Opt-in, host-to-host application. Preparation, first invocation, complete
// diagnostics and sampled steady-state execution are separate measurements.
#include <axon/heterogeneous.hpp>
#include <axon/workload_trace.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <numeric>
#include <optional>
#include <sstream>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace axon::hetero;
namespace trace = axon::workload;
using Clock = std::chrono::steady_clock;
using Ns = std::uint64_t;
using Data = std::vector<float>;
constexpr Ns deadline = 1000000;
constexpr unsigned block = 16;
constexpr MemoryLimits limits{256u<<20,256u<<20,128u<<20,512u<<20};
Ns elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
void require(bool ok) { if (!ok) throw std::runtime_error("application check failed"); }
Data values(size_t n, unsigned seed) {
    Data data(n);
    std::mt19937 rng(seed);
    for (auto& v:data) v=float(int(rng()%5)-2);
    return data;
}
Data reference(Product s, const Data& w, const Data& x) {
    Data result(s.rows*s.columns);
    // Exactly representable small integer sums in both stages.
    for (size_t i=0;i<s.rows;++i)
        for (size_t k=0;k<s.inner;++k)
            for (size_t j=0;j<s.columns;++j)
                result[i*s.columns+j]+=w[i*s.inner+k]*x[k*s.columns+j];
    return result;
}
struct Capture {
    std::array<trace::Event,128> events{};
    size_t count{};
    static void receive(const trace::Event& e, void* p) noexcept {
        auto& c=*static_cast<Capture*>(p);
        if (c.count<c.events.size()) c.events[c.count]=e;
        ++c.count;
    }
    void write() const {
        require(count<=events.size());
        std::cout<<'[';
        for (size_t i=0;i<count;++i) {
            if (i) std::cout<<',';
            std::ostringstream line;
            trace::write_json(line,events[i]);
            auto json=line.str();
            if (json.ends_with(char(10))) json.pop_back();
            std::cout<<json;
        }
        std::cout<<']';
    }
};
struct Arm {
    std::string name;
    bool bound{};
    std::unique_ptr<RowPlan> plan;
    std::span<float> x,y;
    Ns setup{},first{};
    Run diagnostic{};
    Ns reduction_ns{};
    std::vector<Ns> times;
};
struct Application {
    Product s;
    Data w,final_w,caller_in,caller_out,result;
    std::array<Data,4> frames,targets;
    std::unique_ptr<RowPlan> second;
    Ns final_setup{};
    float checksum{};
    Run final_run{};
    explicit Application(Product shape,bool mixed,const RowEngine& cpu)
        :s(shape),w(values(s.rows*s.inner,114)),caller_in(s.inner*s.columns),caller_out(s.rows*s.columns) {
        const Product reduction{8,s.rows,s.columns,32};
        if (mixed) {
            final_w=values(8*s.rows,678);
            result.resize(8*s.columns);
            const auto start=Clock::now();
            second=std::make_unique<RowPlan>(cpu,reduction,Placement{8},std::as_bytes(std::span(final_w)));
            final_setup=elapsed(start);
        }
        for (unsigned i=0;i<frames.size();++i) {
            frames[i]=values(caller_in.size(),92+i);
            auto middle=reference(s,w,frames[i]);
            targets[i]=mixed ? reference(reduction,final_w,middle):std::move(middle);
        }
    }
    Ns call(Arm& a, Ns step, trace::Scope* watch=nullptr, bool detail=false) {
        const unsigned f=step%frames.size();
        auto begin=Clock::now();
        std::copy(frames[f].begin(),frames[f].end(),a.x.begin());
        if (watch) watch->context({1,{1,step+1,1},{2,step+1,1},0,deadline,2*step+1});
        const auto r=a.bound ? a.plan->execute_bound(detail):a.plan->execute<float>(a.x,a.y,0,detail);
        std::span<const float> output=a.y;
        if (second) {
            if (watch) watch->context({2,{2,step+1,1},{3,step+1,1},0,deadline,2*step+2});
            final_run=second->execute<float>(a.y,result,0,detail);
            output=result;
        }
        float sum=0;
        for (size_t j=0;j<output.size();j+=64) sum+=output[j];
        checksum+=sum;
        const auto dt=elapsed(begin);
        require(std::equal(output.begin(),output.end(),targets[f].begin(),targets[f].end()));
        require(a.name!="gdr" || r.gdr==a.x.size_bytes());
        if (detail) { a.diagnostic=r; a.reduction_ns=final_run.cpu_end-final_run.cpu_begin; }
        return dt;
    }
};
template<class T> void array_json(const std::vector<T>& v) {
    std::cout<<'[';
    for (size_t i=0;i<v.size();++i) std::cout<<(i?",":"")<<v[i];
    std::cout<<']';
}
void run(const char* label, Product s, bool mixed, RowEngine& cpu, RowEngine* gpu,
         bool bar, Ns cpu_init, Ns gpu_init, unsigned session, unsigned blocks, std::string wanted) {
    Application app(s,mixed,cpu);
    std::vector<Arm> arms;
    const auto count=blocks*block;
    auto add=[&](std::string name, Placement p, bool bound) {
        Arm a;
        a.name=name;
        a.bound=bound;
        const auto start=Clock::now();
        a.plan=std::make_unique<RowPlan>(p.cpu_rows==s.rows ? cpu:*gpu,s,p,std::as_bytes(std::span(app.w)));
        if (a.plan->actual().exchange!=p.exchange) return;
        a.x=bound ? a.plan->buffer<float>(false):std::span(app.caller_in);
        a.y=bound ? a.plan->buffer<float>(true):std::span(app.caller_out);
        a.setup=elapsed(start)+app.final_setup;
        a.first=app.call(a,0);
        a.times.resize(count);
        arms.push_back(std::move(a));
    };
    if (gpu) {
        add("dma",{},false);
        add("pinned",{},true);
        if (gpu->mapped()) add("mapped",{0,Exchange::mapped},true);
        if (bar) add("gdr",{0,Exchange::gdr},true);
        add("split",{s.rows/16},true);
    }
    add("cpu",{s.rows},false);
    if (!gpu) add("cpu1",{s.rows},true);
    for (auto& a:arms) {
        for (unsigned f=0;f<4;++f) app.call(a,f);
        app.call(a,0,nullptr,true);
    }
    const size_t observe=arms.size();
    size_t applied=0;
    if (!wanted.empty()) {
        auto it=std::find_if(arms.begin(),arms.end(),[&](auto& a){return a.name==wanted;});
        require(it!=arms.end());
        applied=size_t(it-arms.begin());
    }
    Capture graph,samples;
    trace::Recorder full({.capacity=32,.async=false},Capture::receive,&graph);
    {
        trace::Scope watch(full);
        for (unsigned f=0;f<4;++f) app.call(arms.front(),f,&watch,true);
    }
    const auto& summary=full.finish();
    require(graph.count==(mixed?8:4) && !summary.dropped && !summary.failed);
    std::vector<Ns> observed(count),replay(count);
    std::vector<size_t> order(observe+1+!wanted.empty()),orders;
    std::iota(order.begin(),order.end(),0);
    orders.reserve(order.size()*blocks);
    std::mt19937 rng(513+session);
    auto before=Clock::now();
    trace::Recorder sampler({.capacity=256,.sample_every=31,.async=true,.phase=session-1},Capture::receive,&samples);
    auto start_ns=elapsed(before);
    for (unsigned b=0;b<blocks;++b) {
        std::shuffle(order.begin(),order.end(),rng);
        orders.insert(orders.end(),order.begin(),order.end());
        for (auto i:order) {
            std::optional<trace::Scope> scope;
            if (i==observe) scope.emplace(sampler);
            auto& a=arms[i<observe?i:(i==observe?0:applied)];
            auto& times=i<observe?a.times:(i==observe?observed:replay);
            for (unsigned j=b*block;j<(b+1)*block;++j)
                times[j]=app.call(a,j,scope?&*scope:nullptr);
        }
    }
    before=Clock::now();
    const auto& stats=sampler.finish();
    auto finish_ns=elapsed(before);
    require(stats.seen==count*(mixed?2:1) && stats.recorded==samples.count && !stats.failed);
    std::cout<<R"({"case":")"<<label<<R"(","session":)"<<session<<R"(,"shape":[)"<<s.rows<<','<<s.inner<<','<<s.columns
        <<R"(],"cpu_init":)"<<cpu_init<<R"(,"gpu_init":)"<<gpu_init<<R"(,"block":)"<<block
        <<R"(,"deadline_ns":)"<<deadline<<R"(,"sample_every":31,"seen":)"<<stats.seen
        <<R"(,"sampled":)"<<stats.sampled<<R"(,"recorded":)"<<stats.recorded<<R"(,"dropped":)"<<stats.dropped
        <<R"(,"start_ns":)"<<start_ns<<R"(,"finish_ns":)"<<finish_ns<<R"(,"graph":)";
    graph.write();
    std::cout<<R"(,"samples":)";
    samples.write();
    std::cout<<R"(,"order":)";
    array_json(orders);
    std::cout<<R"(,"correct":true,"checksum":)"<<app.checksum<<R"(,"arms":[)";
    for (auto& a:arms) {
        auto m=a.plan->storage();
        const auto& r=a.diagnostic;
        if (app.second) {
            auto f=app.second->storage();
            m.host+=f.host; m.device+=f.device; m.pinned+=f.pinned;
        }
        std::cout<<R"({"route":")"<<a.name<<R"(","setup":)"<<a.setup<<R"(,"first":)"<<a.first
            <<R"(,"host":)"<<m.host<<R"(,"device":)"<<m.device<<R"(,"pinned":)"<<m.pinned
            <<R"(,"weight_upload":)"<<m.weight_upload<<R"(,"h2d":)"<<r.h2d<<R"(,"d2h":)"<<r.d2h
            <<R"(,"mapped":)"<<r.mapped<<R"(,"gdr":)"<<r.gdr<<R"(,"local":)"<<r.local
            <<R"(,"fences":)"<<r.fences<<R"(,"cpu_ns":)"<<r.cpu_end-r.cpu_begin+a.reduction_ns
            <<R"(,"gpu_interval":)"<<r.gpu_interval<<R"(,"overlap_lower":)"<<r.overlap_lower<<R"(,"ns":)";
        array_json(a.times);
        std::cout<<"},";
    }
    std::cout<<R"({"route":"observe","ns":)";
    array_json(observed);
    if (!wanted.empty()) {
        std::cout<<R"(},{"route":"apply","selected":")"<<wanted<<R"(","ns":)";
        array_json(replay);
    }
    std::cout<<"}]}\n";
}
// A single route in a new process. No other plan or consumer can warm up
// CUDA or the allocator. No probe of a GPU when the applied plan is CPU-only.
void fresh(bool gpu_mode,bool bar,unsigned session,std::string label,std::string mode,std::string route) {
    require(session>=1 && session<=6);
    require(label=="small" || label=="large" || label=="mixed");
    const bool observe=mode=="observe";
    require(mode=="apply" || ((mode=="baseline" || observe) && route==(gpu_mode?"dma":"cpu")));
    const Product s=label=="small"?Product{512,16,1,32}:
                    label=="large"?Product{2048,32,128,32}:Product{2048,64,8,32};
    const bool on_cpu=route=="cpu" || route=="cpu1";
    require(on_cpu || (gpu_mode && (route=="dma" || route=="pinned" ||
            route=="mapped" || (route=="gdr" && bar) || route=="split")));
    auto start=Clock::now();
    RowEngine cpu({-1,false,0,limits});
    std::unique_ptr<RowEngine> gpu;
    if (!on_cpu) gpu=std::make_unique<RowEngine>(Resources{0,true,route=="gdr"?65536u:0u,limits});
    auto init=elapsed(start);
    Application app(s,label=="mixed",cpu);
    Arm a;
    a.name=route;
    a.bound=route!="dma" && route!="cpu";
    a.times.resize(512);
    Placement p{on_cpu?s.rows:(route=="split"?s.rows/16:0),
                route=="mapped"?Exchange::mapped:(route=="gdr"?Exchange::gdr:Exchange::dma)};
    start=Clock::now();
    a.plan=std::make_unique<RowPlan>(on_cpu?cpu:*gpu,s,p,std::as_bytes(std::span(app.w)));
    require(a.plan->actual().exchange==p.exchange);
    a.x=a.bound?a.plan->buffer<float>(false):std::span(app.caller_in);
    a.y=a.bound?a.plan->buffer<float>(true):std::span(app.caller_out);
    a.setup=elapsed(start)+app.final_setup;
    Capture samples;
    std::optional<trace::Recorder> recorder;
    std::optional<trace::Scope> scope;
    start=Clock::now();
    if (observe) {
        recorder.emplace(trace::Options{.capacity=256,.sample_every=31,.async=true,.phase=session-1},
                         Capture::receive,&samples);
        scope.emplace(*recorder);
    }
    const auto start_ns=observe?elapsed(start):0;
    a.first=app.call(a,0,observe?&*scope:nullptr);
    for (size_t j=0;j<a.times.size();++j)
        a.times[j]=app.call(a,j+1,observe?&*scope:nullptr);
    start=Clock::now();
    scope.reset();
    const auto stats=observe?recorder->finish():trace::Summary{};
    recorder.reset();
    const auto finish_ns=observe?elapsed(start):0;
    const auto expected=observe?(a.times.size()+1)*(app.second?2:1):0;
    require(stats.seen==expected && stats.recorded==samples.count && !stats.failed);
    std::cout<<R"({"case":")"<<label<<R"(","session":)"<<session<<R"(,"mode":")"<<mode
        <<R"(","route":")"<<route<<R"(","init":)"<<init<<R"(,"setup":)"<<a.setup
        <<R"(,"start_ns":)"<<start_ns<<R"(,"finish_ns":)"<<finish_ns<<R"(,"first":)"<<a.first
        <<R"(,"seen":)"<<stats.seen<<R"(,"recorded":)"<<stats.recorded<<R"(,"dropped":)"<<stats.dropped
        <<R"(,"checksum":)"<<app.checksum<<R"(,"correct":true,"ns":)";
    array_json(a.times);
    std::cout<<"}\n";
}
} // namespace

int main(int argc,char** argv) try {
    const std::string mode=argc>1?argv[1]:"";
    const bool test=mode=="--self-test",bar=mode=="--gpu-bar";
    if (test) require(argc==2);
    else require((argc==3 || argc==6 || argc==7) && (bar || mode=="--gpu" || mode=="--cpu"));
    const unsigned session=test?1:unsigned(std::stoul(argv[2]));
    if (argc==7 && !test && std::string_view(argv[3])=="--single") {
        fresh(mode!="--cpu",bar,session,argv[4],argv[5],argv[6]);
        return 0;
    }
    require(session>=1 && session<=5 && (test || (session>2)==(argc==6)));
    auto start=Clock::now();
    RowEngine cpu({-1,false,0,limits});
    const Ns cpu_init=elapsed(start);
    std::unique_ptr<RowEngine> gpu;
    Ns gpu_init=0;
    if (mode=="--gpu" || bar) {
        start=Clock::now();
        gpu=std::make_unique<RowEngine>(Resources{0,true,bar?65536u:0u,limits});
        gpu_init=elapsed(start);
    }
    auto one=[&](int i,const char* name, Product s) {
        run(name,s,i==2,cpu,gpu.get(),bar,cpu_init,gpu_init,session,test?2:32,argc==6?argv[3+i]:"");
    };
    one(0,"small",{512,16,1,32});
    one(1,"large",{test?128u:2048u,32,128,32});
    one(2,"mixed",{2048,64,8,32});
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
