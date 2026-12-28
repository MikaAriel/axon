#include <axon/heterogeneous.hpp>
#include <axon/abi/numeric.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>
#include <sys/resource.h>
#ifdef AXON_HAS_CUDA
#include <cuda.h>
#endif

namespace {
using namespace axon::hetero;
using namespace std;
using Clock=chrono::steady_clock;
using NS=uint64_t;
constexpr MemoryLimits limits{256u<<20,256u<<20,192u<<20,512u<<20};
constexpr int training=48, testing=112;
NS ns(Clock::time_point t) {
    return chrono::duration_cast<chrono::nanoseconds>(Clock::now()-t).count();
}
size_t available(bool gpu) {
#ifdef AXON_HAS_CUDA
    if (gpu) {
        CUcontext context{}, previous{};
        CUdevice dev{};
        size_t free{}, total{};
        if (cuDeviceGet(&dev,0) || cuDevicePrimaryCtxRetain(&context,dev) ||
            cuCtxPushCurrent(context) || cuMemGetInfo(&free,&total) ||
            cuCtxPopCurrent(&previous) || cuDevicePrimaryCtxRelease(dev))
            throw runtime_error("device memory snapshot");
        return free;
    }
#else
    (void)gpu;
#endif
    return 0;
}
template<class Range> void array_json(const Range& a) {
    cout<<"[";
    bool comma=false;
    for (auto i:a) {
        if (comma) cout<<",";
        cout<<i;
        comma=true;
    }
    cout<<"]";
}
struct Arm {
    const char* name;
    unique_ptr<RowPlan> plan;
    NS init, setup, first{};
    Run bytes{};
    vector<NS> train, hold, order;
    array<array<NS,8>,4> traces{};
    double error{};
};
NS cpu_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t)) throw runtime_error("cpu clock");
    return t.tv_sec*1000000000ULL+t.tv_nsec;
}

// Independent confirmation: one live plan at a time, no cache-displacing
// arm changes or correctness scans between successive calls. Time the actual
// 1000-call wall interval, including the one-scalar input change and clocks.
template<class T>
bool repeat_plan(RowEngine& engine,NS init,Product s,const vector<T>& weights,
                 const array<vector<T>,4>& xs,const array<vector<T>,4>& refs,
                 Placement p,const char* name,int session,int position) {
    const auto [m,k,n,bits]=s;
    vector<T> out(m*n);
    array<NS,1000> times{};
    const auto start=Clock::now();
    RowPlan plan(engine,s,p,as_bytes(span(weights)));
    auto setup=ns(start);
    if (plan.actual().exchange!=p.exchange) return false;
    for (int phase=0;phase<2;++phase) {
        int bound=phase^(session%2);
        auto input=bound ? plan.buffer<T>(false):span<T>();
        auto y=bound ? plan.buffer<T>(true):span(out);
        if (bound) copy(xs[0].begin(),xs[0].end(),input.begin());
        auto x=xs[0];
        double error=0;
        auto validate=[&](int index) {
            for (size_t i=0;i<y.size();++i) {
                const double expected=refs[index][i],diff=abs(y[i]-expected);
                if (!isfinite(diff) || diff>2e-11*(1+abs(expected)))
                    throw runtime_error("repeat result");
                error=max(error,diff);
            }
        };
        auto call=[&](int index) {
            if (bound) input[0]=xs[index][0];
            else x[0]=xs[index][0];
            const auto t=Clock::now();
            if (bound) plan.execute_bound();
            else plan.execute<T>(x,y);
            return ns(t);
        };
        for (int i=0;i<2;++i) {
            fill(y.begin(),y.end(),numeric_limits<T>::quiet_NaN());
            call(i);
            validate(i);
        }
        const auto cpu_start=cpu_ns();
        const auto begin=Clock::now();
        for (size_t i=0;i<times.size();++i) times[i]=call(i%2);
        const auto wall=ns(begin);
        const auto process_cpu=cpu_ns()-cpu_start;
        validate(1);
        rusage usage{};
        if (getrusage(RUSAGE_SELF,&usage)) throw runtime_error("rss");
        cout<<"{\"session\":"<<session<<",\"m\":"<<m<<",\"k\":"<<k<<",\"n\":"<<n
            <<",\"bound\":"<<bound<<",\"arm\":\""<<name<<"\",\"order\":"<<position
            <<",\"setup\":"<<setup<<",\"init\":"<<init<<",\"wall\":"<<wall
            <<",\"process_cpu\":"<<process_cpu<<",\"rss_kib\":"<<usage.ru_maxrss
            <<",\"free_device\":"<<available(p.cpu_rows<m)
            <<",\"max_error\":"<<setprecision(15)<<error<<",\"ns\":";
        array_json(times);
        cout<<"}\n";
    }
    return true;
}

template<class T>
void suite(RowEngine& cpu,RowEngine* gpu,NS ci,NS gi,bool blas,int session, Product s,bool repeats) {
    const auto [m,k,n,bits]=s;
    mt19937 rng(121*m+37*k+n+bits+session*499+(repeats?120593:0));
    auto fill_random=[&](vector<T>& x) {
        for (auto& v:x) v=T(int(rng()%2049)-1024)/1024;
    };
    vector<T> weights(m*k), out(m*n);
    fill_random(weights);
    // Disjoint input sets for calibration and held-out calls.
    array<vector<T>,4> inputs, refs;
    for (int a=0;a<4;++a) {
        auto& x=inputs[a];
        auto& y=refs[a];
        x.resize(k*n);
        fill_random(x);
        if (repeats && a==1) { x=inputs[0]; x[0]=x[0]>.5 ? -1:1; }
        y.resize(m*n);
        for (size_t i=0;i<m;++i) for (size_t j=0;j<n;++j) {
            long double v=0;
            for (size_t z=0;z<k;++z) v+=static_cast<long double>(weights[i*k+z])*x[z*n+j];
            y[i*n+j]=static_cast<T>(v);
        }
    }
    vector<pair<const char*,Placement>> specs{{"cpu",{m,{}, {},false,AXON_NUMERIC_AXON}}};
    if (blas) specs.push_back({"blas",{m,{},{},false,AXON_NUMERIC_OPENBLAS}});
    if (gpu) {
        specs.push_back({"dma",{}});
        if (gpu->mapped()) {
            specs.push_back({"mapped",{0,Exchange::mapped}});
            specs.push_back({"hm",{m/4,Exchange::mapped}});
        }
        if (k*n*sizeof(T)<=65536) specs.push_back({"gdr",{0,Exchange::gdr}});
        if (n>1) specs.push_back({"lt",{0,{}, {},true}});
        specs.push_back({"h8",{m/8}});
        specs.push_back({"h4",{m/4}});
        specs.push_back({"h2",{m/2}});
        specs.push_back({"h34",{3*m/4}});
        specs.push_back({"serial",{m/4,{},Schedule::serial}});
        specs.push_back({"worker",{m/4,{},Schedule::worker}});
        if (blas) specs.push_back({"hb",{m/4,{},{},false,AXON_NUMERIC_OPENBLAS}});
    }
    if (session%2==0) reverse(specs.begin(),specs.end());
    shuffle(specs.begin(),specs.end(),rng);
    vector<Arm> arms;
    int position=0;
    for (auto [name,p]:specs) {
        if (p.cpu_rows && !p.cpu_provider) p.cpu_provider=AXON_NUMERIC_AXON;
        if (repeats) {
            // Count only actual arms. GDR may downgrade before submission.
            const auto actual=repeat_plan(p.cpu_rows==m ? cpu:*gpu,p.cpu_rows==m ? ci:gi,
                s,weights,inputs,refs,p,name,session,position);
            position+=actual;
            continue;
        }
        auto start=Clock::now();
        auto plan=make_unique<RowPlan>(p.cpu_rows==m ? cpu:*gpu,s,p,as_bytes(span(weights)));
        auto setup=ns(start);
        if (plan->actual().exchange!=p.exchange) continue; // never label fallback as GDR
        Arm a{};
        a.name=name;
        a.plan=move(plan);
        a.init=p.cpu_rows==m ? ci:gi;
        a.setup=setup;
        arms.push_back(move(a));
    }
    if (repeats) return;
    const size_t free=available(gpu!=nullptr);
    const auto peak=cpu.peak_bytes()+(gpu ? gpu->peak_bytes():0);
    vector<size_t> order(arms.size());
    iota(order.begin(),order.end(),0);
    for (int phase=0;phase<2;++phase) {
        const int bound=phase^(session%2);
        auto one=[&](Arm& a,int index,bool trace) {
            const auto& x=inputs[index];
            auto y=bound ? a.plan->buffer<T>(true) : span(out);
            if (bound) copy(x.begin(),x.end(),a.plan->buffer<T>(false).begin());
            fill(y.begin(),y.end(),numeric_limits<T>::quiet_NaN());
            auto t=Clock::now();
            const auto r=bound ? a.plan->execute_bound(trace):a.plan->execute<T>(x,y,0,trace);
            const auto cost=ns(t);
            if (r.gdr==0 && a.plan->actual().exchange==Exchange::gdr)
                throw runtime_error("unexpected GDR fallback");
            a.bytes=r;
            for (size_t i=0;i<y.size();++i) {
                double ref=refs[index][i];
                double diff=abs(y[i]-ref);
                if (!isfinite(diff) || diff>(bits==32 ? 2e-4+1e-4*abs(ref):2e-11*(1+abs(ref))))
                    throw runtime_error(string(a.name)+" incorrect output");
                a.error=max(a.error,diff);
            }
            return cost;
        };
        for (auto& a:arms) {
            a.train.clear(); a.hold.clear(); a.order.clear(); a.error=0;
            a.first=one(a,0,false);
        }
        auto paired=[&](int count,bool held) {
            for (int i=0;i<count;++i) {
                shuffle(order.begin(),order.end(),rng);
                for (size_t pos=0;pos<order.size();++pos) {
                    auto& a=arms[order[pos]];
                    auto cost=one(a,2*int(held)+(i%2),false);
                    (held ? a.hold:a.train).push_back(cost);
                    a.order.push_back(pos);
                }
            }
        };
        auto calibration=Clock::now();
        paired(training,false);
        vector<Observation> obs;
        for (auto& a:arms) {
            auto t=a.train;
            sort(t.begin(),t.end());
            auto p=a.plan->actual();
            obs.push_back({p,p.schedule==Schedule::serial ? 0:t[(t.size()-1)/2],
                t.back(),a.setup,a.plan->storage()});
        }
        const auto choice=axon::hetero::select(obs,limits,1000);
        const auto calibration_ns=ns(calibration);
        paired(testing,true);
        for (auto& a:arms) for (auto& trace:a.traces) {
            one(a,2,true);
            auto r=a.bytes;
            trace={r.cpu_begin,r.cpu_end,r.submit_begin,r.submit_end,r.gpu_done,
                   r.join,r.gpu_interval,r.overlap_lower};
        }
        rusage usage{};
        if (getrusage(RUSAGE_SELF,&usage)) throw runtime_error("rss snapshot");
        for (size_t i=0;i<arms.size();++i) {
            auto& a=arms[i];
            auto b=a.bytes;
            auto p=a.plan->storage();
            cout<<"{\"session\":"<<session<<",\"bits\":"<<bits<<",\"m\":"<<m
                <<",\"k\":"<<k<<",\"n\":"<<n<<",\"bound\":"<<bound<<",\"arm\":\""<<a.name
                <<"\",\"cpu_rows\":"<<a.plan->actual().cpu_rows<<",\"chosen\":"<<(choice==i)
                <<",\"kernel\":\""<<a.plan->cpu_kernel()<<"\",\"init\":"<<a.init
                <<",\"phase\":"<<phase<<",\"calibration_ns\":"<<calibration_ns
                <<",\"setup\":"<<a.setup<<",\"first\":"<<a.first<<",\"host\":"<<p.host
                <<",\"device\":"<<p.device<<",\"pinned\":"<<p.pinned<<",\"physical\":"<<p.physical
                <<",\"allocations\":"<<p.allocations<<",\"weight\":"<<p.weight_upload
                <<",\"h2d\":"<<b.h2d<<",\"d2h\":"<<b.d2h<<",\"local\":"<<b.local
                <<",\"mapped\":"<<b.mapped<<",\"gdr\":"<<b.gdr<<",\"fences\":"<<b.fences
                <<",\"peak\":"<<peak<<",\"rss_kib\":"<<usage.ru_maxrss<<",\"free_device\":"<<free
                <<",\"max_error\":"<<setprecision(15)<<a.error<<",\"train\":";
            array_json(a.train);
            cout<<",\"hold\":"; array_json(a.hold);
            cout<<",\"order\":"; array_json(a.order);
            cout<<",\"traces\":[";
            for (int j=0;j<4;++j) {
                if (j) cout<<",";
                array_json(a.traces[j]);
            }
            cout<<"]}\n";
        }
        cout.flush();
    }
}
} // namespace

int main(int argc,char** argv) try {
    bool cuda=false, blas=false, event=false, repeats=false;
    int session=1;
    for (int i=1;i<argc;++i) {
        string_view arg=argv[i];
        if (arg=="--gpu") cuda=true;
        else if (arg=="--repeat") repeats=true;
        else if (arg=="--event") event=true;
        else if (arg=="--blas") blas=true;
        else if (arg=="--session" && i+1<argc) session=stoi(argv[++i]);
        else throw invalid_argument("usage: [--gpu] [--repeat] [--event] [--blas] [--session 1..3]");
    }
    if (session<1 || session>3) throw invalid_argument("session");
    auto t=Clock::now();
    RowEngine cpu({-1,false,0,limits});
    const auto ci=ns(t);
    t=Clock::now();
    unique_ptr<RowEngine> gpu;
    if (cuda) gpu=make_unique<RowEngine>(Resources{0,true,65536,limits,event});
    const auto gi=ns(t);
    vector<Product> cases;
    for (unsigned bits:{32,64})
        for (auto [m,k,n]:initializer_list<array<size_t,3>>{
            {65536,3,1},{65536,16,1},{8192,128,1},{2048,512,1},
            {4096,32,8},{512,256,64},{1024,64,32}})
            cases.push_back({m,k,n,bits});
    mt19937 seed(910+session);
    shuffle(cases.begin(),cases.end(),seed);
    for (auto s:cases) {
        if (repeats && (s.bits!=64 || !((s.rows==65536 && s.inner==16) || s.rows==4096))) continue;
        if (s.bits==32) suite<float>(cpu,gpu.get(),ci,gi,blas,session,s,repeats);
        else suite<double>(cpu,gpu.get(),ci,gi,blas,session,s,repeats);
    }
} catch (const exception& e) {
    cerr<<e.what()<<"\n";
    return 1;
}
