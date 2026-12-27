// AXON end-to-end measurements. Run contexts sequentially to avoid interference
// from our own comparisons. Captures setup separately from execution latency.
#include <axon/array.hpp>
#include <axon/task/graph.hpp>
#include <axon/task/slot_worker.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iostream>
#include <string_view>
#include <thread>

namespace {
using namespace axon;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
auto elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}
void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}
constexpr unsigned n=1024;
constexpr std::uint64_t vector_bytes=n*sizeof(float);
constexpr std::uint64_t matrix_bytes=n*vector_bytes;
constexpr std::uint64_t fft_bytes=(n/2+1)*2*sizeof(float);

// Both plans borrow the same buffers. Alternate the order to balance cache warmth.
void compare_cpu(unsigned repetitions) {
    RuntimeOptions opts;
    opts.numeric_only=true;
    opts.calibration_budget_bytes=0;
    opts.managed_budget=std::make_shared<memory::MemoryBudget>(32<<20);
    Runtime runtime(opts);
    runtime.initialize();
    std::vector<float> matrix(n*n), x(n), y(n);
    for (unsigned i=0;i<n;++i) matrix[i*n+i]=1;
    std::vector<long long> native_times(repetitions), array_times(repetitions);
    auto reserved=[&]{return opts.managed_budget->stats().reserved_bytes;};
    const auto base=reserved();
    auto t=Clock::now();
    const math::MatrixView<float> m{matrix,n,n};
    auto native=runtime.prepare_gemv(m,x,y);
    const auto native_setup=elapsed(t);
    const auto after_native=reserved();
    t=Clock::now();
    auto ctx=runtime.arrays({.device=-1,.copy_never=true});
    auto a=ctx.borrow({matrix.data(),matrix_bytes,n,n,n,32,0,-1,0});
    auto in=ctx.borrow({x.data(),vector_bytes,n,1,1,32,0,-1,0});
    auto out=ctx.borrow({y.data(),vector_bytes,n,1,1,32,0,-1,1});
    auto plan=ctx.prepare_gemv(a,in,out);
    const auto array_setup=elapsed(t);
    const auto after_array=reserved();
    for (unsigned i=0;i<repetitions;++i) {
        x[i%n]=float(i+1);
        for (unsigned j=0;j<2;++j) {
            std::fill(y.begin(),y.end(),-1.0f);
            if ((i+j)%2) {
                t=Clock::now();
                const auto status=native.execute(m,x,y);
                native_times[i]=elapsed(t);
                check(status==AXON_OK,"native GEMV failed");
            } else {
                t=Clock::now();
                plan.execute(a,in,out);
                array_times[i]=elapsed(t);
            }
            check(x==y,"wrong CPU comparison output");
        }
    }
    check(reserved()==after_array,"managed reservation changed during execution");
    auto report=[&](const char* api,auto& times,auto setup,auto bytes) {
        std::sort(times.begin(),times.end());
        std::cout<<"{\"api\":\""<<api<<"\",\"n\":"<<n<<",\"calls\":"<<times.size()
                 <<",\"setup_ns\":"<<setup<<",\"additional_managed_bytes\":"<<bytes
                 <<",\"p50_ns\":"<<times[times.size()/2]<<",\"max_ns\":"<<times.back()<<"}\n";
    };
    report("NumericPlan",native_times,native_setup,after_native-base);
    report("ArrayPlan",array_times,array_setup,after_array-after_native);
}

void experiment(int device,unsigned repetitions) {
    RuntimeOptions opts;
    opts.numeric_only=true;
    opts.calibration_budget_bytes=0;
    opts.managed_budget=std::make_shared<memory::MemoryBudget>(32<<20);
    Runtime runtime(opts);
    runtime.initialize();
    std::vector<float> matrix(n*n);
    for (unsigned i=0;i<n;++i) matrix[i*n+i]=1;
    auto t=Clock::now();
    auto ctx=runtime.arrays({.device=device,.pinned_bytes=8<<20,.device_bytes=48<<20});
    auto a=ctx.constant(ctx.borrow({matrix.data(),matrix_bytes,n,n,n,32,0,-1,0}));
    auto x=ctx.empty({nullptr,0,n,1,1,32,0,-1,1},device>=0);
    auto y=ctx.empty(x.descriptor(),device>=0);
    auto plan=ctx.prepare_gemv(a,x,y);
    auto setup=elapsed(t);
    auto* src=static_cast<float*>(x.descriptor().data);
    auto* dst=static_cast<float*>(y.descriptor().data);
    std::vector<long long> timings(repetitions);
    const auto stats=opts.managed_budget->stats();
    auto execute=[&](unsigned i) {
        src[i%n]=float(i+1);
        const auto start=Clock::now();
        plan.execute(a,x,y);
        const auto duration=elapsed(start);
        check(std::equal(src,src+n,dst),"wrong GEMV result");
        return duration;
    };
    const auto first=execute(0);
    constexpr unsigned warmup=5;
    for (unsigned i=1;i<=warmup;++i) execute(i);
    auto thread_ns=[] {
        timespec ts{};
        check(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)==0,"thread CPU clock unavailable");
        return ts.tv_sec*1000000000LL+ts.tv_nsec;
    };
    const auto cpu_start=thread_ns();
    for (unsigned i=0;i<repetitions;++i) timings[i]=execute(i+warmup+1);
    const auto cpu_ns=thread_ns()-cpu_start;
    check(stats.peak_bytes==opts.managed_budget->stats().peak_bytes,"unexpected new managed allocations");
    std::sort(timings.begin(),timings.end());
    auto percentile=[&](unsigned p) { return timings[(repetitions*p-1)/100]; };
    std::cout<<"{\"workload\":\"gemv\",\"n\":"<<n<<",\"setup_ns\":"<<setup
             <<",\"first_ns\":"<<first<<",\"warmup\":"<<warmup<<",\"samples\":"<<repetitions
             <<",\"thread_cpu_ns\":"<<cpu_ns<<",\"p50_ns\":"<<percentile(50)
             <<",\"p95_ns\":"<<percentile(95)<<",\"p99_ns\":"<<percentile(99)
             <<",\"max_ns\":"<<timings.back()
             <<",\"plan\":"<<plan.diagnostics()<<",\"context\":"<<ctx.diagnostics()<<"}\n";

    // GEMV -> RFFT. Only CPU endpoints cross the device boundary.
    using V=task::GraphValue;
    auto gemv=numeric_options(AXON_NUMERIC_MATMUL,32,1);
    gemv.m=gemv.k=n;
    const task::ArrayNode nodes[]{
        {gemv,V::input(0),V::input(1)},
        {numeric_options(AXON_NUMERIC_RFFT,32,n),V::node(0),{}}};
    auto spectrum=ctx.empty({nullptr,0,n/2+1,1,1,32,1,-1,1},device>=0);
    const Array inputs[]{a,x};
    task::ArrayGraphPlan graph(ctx,nodes,inputs,spectrum);
    std::fill_n(src,n,1.0f);
    auto run=[&](const context&,unsigned,task::SlotTicket) -> result<int> {
        return graph.try_execute(inputs,spectrum);
    };
    task::SlotWorker<unsigned,int> worker({.slots=1,.budget=opts.managed_budget},run);
    auto ticket=worker.try_submit(context::for_timeout(5s),0);
    check(bool(ticket),"worker rejected");
    auto deadline=Clock::now()+10s;
    auto completion=worker.try_take();
    while (!completion && Clock::now()<deadline) {
        std::this_thread::yield();
        completion=worker.try_take();
    }
    check(completion && completion->outcome && *completion->outcome==AXON_OK,"array slot failure");
    auto* f=static_cast<float*>(spectrum.descriptor().data);
    check(f[0]==n,"incorrect DC");
    for (unsigned i=1;i<fft_bytes/sizeof(float);++i)
        check(std::abs(f[i])<1e-4f,"unexpected FFT component");
    std::cout<<"{\"workload\":\"gemv_rfft\",\"intermediate_bytes\":"<<graph.intermediate_bytes_per_slot()
             <<",\"queue_ns\":"<<completion->queue_ns<<",\"service_ns\":"<<completion->service_ns
             <<",\"context\":"<<ctx.diagnostics()<<"}\n";
}
}
int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("usage: axon_array_bench cpu|cuda|compare repetitions");
    const std::string_view target=argv[1];
    const int count=std::stoi(argv[2]);
    check((target=="cuda" || target=="cpu" || target=="compare") && count>0 && count<=1000000,"invalid arguments");
    if (target=="compare") compare_cpu(count);
    else experiment(target=="cuda" ? 0 : -1,count);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
