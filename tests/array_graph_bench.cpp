// A fresh process measures one CUDA graph configuration. Input generation and
// result verification are outside each latency sample and inside the CPU total.
#include <axon/device.hpp>
#include <axon/task/graph.hpp>

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace axon;
using Clock = std::chrono::steady_clock;
using Mode = ArrayGraphMode;
using V = task::GraphValue;
using std::string_view;
constexpr string_view usage =
    "axon_array_graph_bench [--mode staged|chained|replay] [--samples N] [--warmup N] "
    "[--n N] [--precision 32|64] [--device N] [--polls -1..256] [--mapped 0|1] "
    "[--bulk 0|1] [--chunk-bytes N] [--chunks-per-wait 1..64]";

struct Options {
    ArrayOptions config{.device=0, .pinned_bytes=64u<<20, .device_bytes=128u<<20};
    unsigned n=1024, precision=32, samples=2400, warmup=5;
    bool bulk{};
    string_view mode="staged";
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Options parse(int argc, char** argv) {
    Options o;
    auto& c = o.config;
    for (int i=1; i<argc; i+=2) {
        require(i+1<argc, "missing option value");
        const string_view key=argv[i], value=argv[i+1];
        auto number=[&](int low, int high) {
            int v{};
            const auto end=value.data()+value.size();
            const auto [p,ec]=std::from_chars(value.data(),end,v);
            require(ec==std::errc{} && p==end && v>=low && v<=high, "invalid numeric argument");
            return v;
        };
        if (key=="--mode") {
            o.mode=value;
            if (value=="staged") c.graph_mode=Mode::staged;
            else if (value=="chained") c.graph_mode=Mode::chained;
            else if (value=="replay") c.graph_mode=Mode::replay;
            else throw std::invalid_argument("unknown graph mode");
        } else if (key=="--samples") o.samples=number(1,1000000);
        else if (key=="--warmup") o.warmup=number(0,10000);
        else if (key=="--n") o.n=number(8,2048);
        else if (key=="--precision") o.precision=number(32,64);
        else if (key=="--device") c.device=number(0,1023);
        else if (key=="--polls") c.latency_polls=c.bulk_polls=number(-1,256);
        else if (key=="--mapped") c.mapped_io=number(0,1);
        else if (key=="--bulk") o.bulk=number(0,1);
        else if (key=="--chunk-bytes") c.chunk_bytes=number(0,1<<30);
        else if (key=="--chunks-per-wait") c.chunks_per_wait=number(1,64);
        else throw std::invalid_argument("unknown option");
    }
    require(std::has_single_bit(o.n) && (o.precision==32 || o.precision==64), "invalid shape");
    require(c.chunk_bytes || c.chunks_per_wait==1, "chunk size required for grouped waits");
    return o;
}

auto elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
auto thread_clock() {
    timespec ts{};
    require(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts)==0,"thread CPU clock unavailable");
    return ts.tv_sec*1000000000LL+ts.tv_nsec;
}

template<class T> void run(const Options& o) {
    const auto n=o.n;
    std::vector<T> weights(n*n);
    // A cyclic shift and scale maps the two varying inputs to samples 0 and
    // N/4. Their complete spectrum has an exact integer reference, including
    // the imaginary sign and both boundary frequencies.
    for (unsigned i=0;i<n;++i) weights[i*n+(i+1)%n]=2;
    std::vector<std::int64_t> times(o.samples);
    RuntimeOptions opts;
    opts.numeric_only=true;
    opts.calibration_budget_bytes=0;
    opts.managed_budget=std::make_shared<memory::MemoryBudget>(128u<<20);
    const auto start=Clock::now();
    Runtime rt(opts);
    rt.initialize();
    auto ctx=rt.arrays(o.config);
    auto a=ctx.constant(ctx.borrow({weights.data(),weights.size()*sizeof(T),n,n,n,o.precision,0,-1,0}));
    auto x=ctx.empty({nullptr,0,n,1,1,o.precision,0,-1,1},true);
    auto y=ctx.empty({nullptr,0,n/2+1,1,1,o.precision,1,-1,1},true);
    require(a.descriptor().device==o.config.device && a.immutable() && x.pinned() && y.pinned(),
            "unexpected graph residency");
    auto gemv=numeric_options(AXON_NUMERIC_MATMUL,o.precision,1);
    gemv.m=gemv.k=n;
    const task::ArrayNode nodes[]{
        {gemv,V::input(0),V::input(1)},
        {numeric_options(AXON_NUMERIC_RFFT,o.precision,n),V::node(0),{}}};
    const Array inputs[]{a,x};
    const auto before_plan=Clock::now();
    task::ArrayGraphPlan graph(ctx,nodes,inputs,y,1,o.bulk);
    const auto plan_setup=elapsed(before_plan);
    const auto setup=elapsed(start);
    auto* src=static_cast<T*>(x.descriptor().data);
    const auto* dst=static_cast<const T*>(y.descriptor().data);
    std::fill_n(src,n,T(0));
    auto execute=[&](unsigned i) {
        const T first=T(int(i%17)-8), quarter=T(int(i%13)-6);
        src[1]=first;
        src[1+n/4]=quarter;
        const auto t=Clock::now();
        const int status=graph.try_execute(inputs,y);
        const auto duration=elapsed(t);
        require(status==AXON_OK && y.generation()==i+1,"graph failed to publish output");
        const T real[]{2*(first+quarter),2*first,2*(first-quarter),2*first};
        const T imag[]{0,-2*quarter,0,2*quarter};
        constexpr T tol=512*std::numeric_limits<T>::epsilon();
        for (unsigned k=0;k<=n/2;++k) {
            require(std::abs(dst[2*k]-real[k%4])<=tol && std::abs(dst[2*k+1]-imag[k%4])<=tol,
                    "incorrect GEMV/RFFT result");
        }
        return duration;
    };
    const auto first=execute(0);
    std::int64_t warmup_ns=0;
    for (unsigned i=1;i<=o.warmup;++i) warmup_ns+=execute(i);
    const auto wall=Clock::now();
    const auto cpu=thread_clock();
    for (unsigned i=0;i<o.samples;++i) times[i]=execute(i+o.warmup+1);
    const auto cpu_ns=thread_clock()-cpu;
    const auto wall_ns=elapsed(wall);
    auto sorted=times;
    std::sort(sorted.begin(),sorted.end());
    auto percentile=[&](unsigned p){return sorted[(o.samples*p-1)/100];};
    std::cout<<std::boolalpha<<R"({"workload":"gemv_rfft","mode":")"<<o.mode
             <<R"(","runtime_build":")"<<device::runtime_build_id()
             <<R"(","math_build":")"<<axon_math_build_id()
             <<R"(","device":)"<<o.config.device<<R"(,"n":)"<<n<<R"(,"precision":)"<<o.precision
             <<R"(,"polls":)"<<o.config.latency_polls<<R"(,"mapped_io":)"<<o.config.mapped_io
             <<R"(,"bulk":)"<<o.bulk<<R"(,"chunk_bytes":)"<<o.config.chunk_bytes
             <<R"(,"chunks_per_wait":)"<<o.config.chunks_per_wait
             <<R"(,"setup_ns":)"<<setup<<R"(,"plan_setup_ns":)"<<plan_setup
             <<R"(,"first_ns":)"<<first<<R"(,"cold_ns":)"<<setup+first
             <<R"(,"warmup":)"<<o.warmup<<R"(,"warmup_ns":)"<<warmup_ns
             <<R"(,"samples":)"<<o.samples<<R"(,"verified_timed":)"<<o.samples
             <<R"(,"thread_cpu_ns":)"<<cpu_ns<<R"(,"elapsed_ns":)"<<wall_ns
             <<R"(,"p50_ns":)"<<percentile(50)<<R"(,"p95_ns":)"<<percentile(95)
             <<R"(,"p99_ns":)"<<percentile(99)<<R"(,"max_ns":)"<<sorted.back()
             <<R"(,"intermediate_bytes":)"<<graph.intermediate_bytes_per_slot()
             <<R"(,"plan":)"<<graph.diagnostics()<<R"(,"context":)"<<ctx.diagnostics()
             <<R"(,"samples_ns":[)";
    for (unsigned i=0;i<o.samples;++i) std::cout<<(i?",":"")<<times[i];
    std::cout<<"]}\n";
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==2 && string_view(argv[1])=="--help") {
        std::cout<<usage<<'\n';
        return 0;
    }
    const auto options=parse(argc,argv);
    if (options.precision==32) run<float>(options);
    else run<double>(options);
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n'<<usage<<'\n';
    return 1;
}
