// One fresh process per row. axon_session_total.py pairs the rows and runs
// the adaptive policy. No profile is read, written or applied here.
#include "inference_cli.hpp"
#include "inference_session_detail.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sys/resource.h>

namespace {
using namespace axon::inference;
using Time=axon::clock::time_point;
using Count=std::uint64_t;
using Vector=std::vector<float>;
constexpr auto usage=R"(usage: axon_infer_total MODEL.axir --route cpu|cpu-fused|cpu-tile|session
  --calls N        Actual requests per fresh process (2..4096)
  --seed N         Synthetic request pair, independent of Session calibration
  --samples N      Calibration samples per Session window (default 128)
  --cpu-threads N  Compute cap for Session or thread count for cpu-tile
  --tile-rows N    Required for cpu-tile only
  --cuda-idle      Permit Session to check one idle GPU by full UUID
  Run python3 -m axon_session_total for matched independent sessions.
)";

struct Args {
    std::filesystem::path model;
    std::string_view route;
    unsigned calls{},seed{},tile{};
    Goal goal;
};

Args parse(int argc,char** argv) {
    if (argc<2) throw std::invalid_argument(usage);
    Args a;
    a.model=argv[1];
    cli::Arguments args(argc,argv,2);
    while (args.next()) {
        const auto opt=args.key();
        if (opt=="--route") a.route=args.value();
        else if (opt=="--calls") a.calls=args.number(2,4096);
        else if (opt=="--seed") a.seed=args.number<unsigned>(1);
        else if (opt=="--tile-rows") a.tile=args.number(1,1<<28);
        else if (opt=="--cpu-threads") a.goal.cpu_threads=args.number(1,16);
        else if (opt=="--samples") a.goal.samples=args.number(2,4096);
        else if (args.flag("--cuda-idle")) a.goal.cuda_idle=true;
        else args.unknown();
    }
    if (!a.calls || !a.seed || (a.route!="cpu" && a.route!="cpu-fused" &&
        a.route!="cpu-tile" && a.route!="session")) throw std::invalid_argument(usage);
    if ((a.route=="cpu-tile")!=bool(a.tile) || (a.route!="session" &&
        (a.goal.cuda_idle || args.seen("--samples") || (a.route!="cpu-tile" && args.seen("--cpu-threads")))))
        throw std::invalid_argument("option does not apply to selected route");
    a.goal.expected_calls=a.calls;
    return a;
}

Count ns(Time a,Time b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();
}

Count cpu_us(const rusage& usage) {
    return Count(usage.ru_utime.tv_sec+usage.ru_stime.tv_sec)*1'000'000+
           usage.ru_utime.tv_usec+usage.ru_stime.tv_usec;
}

std::array<Vector,2> inputs(const Args& a) {
    // Only read the input extent before the clock. The actual SDK entry
    // point must still open and validate the complete AXIR independently.
    std::ifstream f(a.model,std::ios::binary);
    std::uint32_t dims[2]{};
    if (!f.seekg(64).read(reinterpret_cast<char*>(dims),sizeof dims) ||
        !dims[0] || !dims[1] || Count(dims[0])*dims[1]>(1u<<28))
        throw std::runtime_error("invalid input extent");
    std::mt19937 rng(a.seed);
    std::array<Vector,2> pair;
    for (auto& x:pair) {
        x.resize(dims[0]*dims[1]);
        for (auto& v:x) v=(int(rng()>>8)-8388608)/8388608.f;
    }
    if (pair[0]==pair[1]) throw std::runtime_error("duplicate synthetic request");
    return pair;
}

std::size_t peak_rss() {
    std::ifstream status("/proc/self/status");
    std::string key;
    for (std::size_t value{}; status>>key;) {
        if (key=="VmHWM:" && status>>value) return value;
        status.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
    }
    return 0;
}

Count percentile(const std::vector<Count>& sorted,Count permille) {
    return sorted[(sorted.size()*permille-1)/1000];
}
} // namespace

int main(int argc,char** argv) try {
    if (cli::help(argc,argv)) { std::cout<<usage; return 0; }
    const auto a=parse(argc,argv);
    const auto x=inputs(a);
    std::array<Vector,2> observed;
    std::vector<Count> durations(a.calls);
    Count setup{},total{};
    double checksum{};
    std::string report;
    std::size_t rss{};
    rusage before{},after{};
    if (getrusage(RUSAGE_SELF,&before)) throw std::runtime_error("cannot measure process usage");
    const auto begin=axon::clock::now();
    auto measure=[&](auto& app) {
        auto y=app.make_output();
        for (auto& v:observed) v.resize(y.size());
        auto end=axon::clock::now();
        setup=ns(begin,end);
        for (unsigned i=0;i<a.calls;++i) {
            const auto start=axon::clock::now();
            app.run(x[i%2],y);
            auto& saved=observed[i%2];
            if (i<2) std::ranges::copy(y,saved.begin());
            else if (y!=saved) throw std::runtime_error("inconsistent output for repeated input");
            checksum+=std::accumulate(y.begin(),y.end(),0.);
            end=axon::clock::now();
            durations[i]=ns(start,end);
        }
        total=ns(begin,end);
        if (getrusage(RUSAGE_SELF,&after)) throw std::runtime_error("cannot measure process usage");
        rss=peak_rss();
    };
    if (a.route=="session") {
        auto app=Session::prepare(a.model,a.goal);
        measure(app);
        report=app.explain();
    } else {
        Options o;
        o.fuse_cpu=a.route!="cpu";
        o.cpu_tile_rows=a.tile;
        o.cpu_threads=a.goal.cpu_threads;
        auto app=Engine::load(a.model,o);
        measure(app);
        report=app.diagnostics();
    }

    // Validate both snapshots outside T(N), after releasing the timed model.
    // Every later output was compared elementwise to its snapshot.
    if (!std::isfinite(checksum)) throw std::runtime_error("nonfinite checksum");
    auto bytes=detail::read_file(a.model);
    auto m=detail::parse(bytes);
    const auto host=detail::host_identity(m);
    m.weights.clear();
    auto cpu=Engine::from_bytes(bytes);
    auto expected=cpu.make_output();
    double max_error{};
    for (unsigned i=0;i<2;++i) {
        cpu.run(x[i],expected);
        if (!detail::matches_reference(observed[i],expected))
            throw std::runtime_error("unfused CPU reference mismatch");
        for (std::size_t j=0;j<expected.size();++j)
            max_error=std::max(max_error,std::abs(double(expected[j])-observed[i][j]));
    }
    const auto first=durations.front();
    std::vector<Count> warm(durations.begin()+1,durations.end());
    std::ranges::sort(warm);
    std::ranges::sort(durations);
    std::cout<<std::setprecision(17)
        <<R"({"schema":"axon.inference.total.v1","consumer":"repeat_check_fp64_sum","route":")"<<a.route
        <<R"(","graph":")"<<m.digest<<R"(","host":")"<<host<<R"(","seed":)"<<a.seed
        <<R"(,"calls":)"<<a.calls<<R"(,"setup_ns":)"<<setup<<R"(,"first_ns":)"<<first
        <<R"(,"total_ns":)"<<total<<R"(,"p50_ns":)"<<percentile(durations,500)
        <<R"(,"p95_ns":)"<<percentile(durations,950)<<R"(,"p99_ns":)"<<percentile(durations,990)
        <<R"(,"p999_ns":)"<<percentile(durations,999)<<R"(,"max_ns":)"<<durations.back()
        <<R"(,"warm_p50_ns":)"<<percentile(warm,500)<<R"(,"warm_p99_ns":)"<<percentile(warm,990)
        <<R"(,"cpu_us":)"<<cpu_us(after)-cpu_us(before)
        <<R"(,"minor_faults":)"<<after.ru_minflt-before.ru_minflt
        <<R"(,"major_faults":)"<<after.ru_majflt-before.ru_majflt
        <<R"(,"voluntary_switches":)"<<after.ru_nvcsw-before.ru_nvcsw
        <<R"(,"involuntary_switches":)"<<after.ru_nivcsw-before.ru_nivcsw
        <<R"(,"device_limit":)"<<(a.goal.cuda_idle ? a.goal.device_bytes : 0)
        <<R"(,"pinned_limit":)"<<(a.goal.cuda_idle ? a.goal.pinned_bytes : 0)
        <<R"(,"rss_kib":)"<<rss<<R"(,"max_abs_error":)"<<max_error
        <<R"(,"checksum":)"<<checksum<<R"(,"report":)"<<report<<"}\n";
} catch (const std::exception& e) {
    std::cerr<<"axon_infer_total: "<<e.what()<<'\n';
    return 1;
}
