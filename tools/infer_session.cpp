#include <axon/inference_session.hpp>

#include "inference_cli.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace axon::inference;
using Clock = axon::clock;
using Path = std::filesystem::path;
using U64 = std::uint64_t;
constexpr std::string_view usage=R"(usage: axon_infer_session MODEL.axir [INPUT.f32 OUTPUT.f32] [options]
  Measure candidate plans, run one request and print JSON with the selection
  rationale. Omit both files for synthetic input. OUTPUT and --trace must be new.

Getting started
  --device cpu|auto      Default cpu. CUDA always requires --cuda-idle.
  --shape ROWSxCOLS      Check the input shape against the model
  --mode throughput|latency|strict   Default latency. Strict needs --deadline-us.
  --latency-us N         Target p99 latency
  --warmup N             Warmups per window (1..4096, default 8)
  --samples N            Requests per window (2..4096, default 128)
  --expected-calls N     Expected calls per preparation for ranking (default 128)
  --cpu-threads N        CPU compute thread limit (1..16, default 1)

Fixed arrivals
  --deadline-us N --period-us N   Set both for independent qualification
  --concurrency N        Outstanding ticket limit (1..256, default 1)
  --burst N              Requests at each release (1..256, default 1)
  --repeats N            Independent qualification checks (2..16, default 2)
  --background-period-us N  --min-background-per-second N
  Either rate option enables background work. Exit 2 means not qualified.
  Observed deadlines do not guarantee hard real-time service.

Profiles and advanced options
  --profiles DIR  --ttl-seconds N  --contention LABEL  --trace FILE
  --profiling standard|auto|qualify   auto uses the private cache and startup budget.
      With period + deadline, qualify offline first using the same options.
  --prepare-budget-ms N   Cooperative auto startup budget (default 2000)
  --canaries FILE        Two distinct packed FP32 calibration inputs, in order
  --require-key SHA256 --require-route NAME
  --async  --affinity  --background  --require-rt-kernel  --no-cpu-tiles  --no-optimize
  --specialized-rows  test CUDA row kernels with fixed arrivals and qualify/auto
  --max-work N  --max-dma-bytes N  --device-bytes N  --pinned-bytes N
  --arena-bytes N  --prepare-arena-bytes N  --slot-bytes N
  --cuda-idle            Authorize one idle GPU by full CUDA_VISIBLE_DEVICES UUID
  --require-split        Require SM partitioning (needs --cuda-idle)
  --cuda-idle --payload-sha256 HEX --cuda-probes FILE   Two fixed CUDA probes

Examples
  axon_infer_session model.axir input.f32 result.f32 --device cpu
  axon_infer_session model.axir --mode strict --deadline-us 5000 --period-us 10000
Options accept --name value or --name=value.
)";

struct Args {
    Goal goal;
    Path model, input, output, trace, probes, canaries;
    std::string digest;
};

U64 nanos(cli::Arguments& args) {
    // Match the Session planner's bound for fixed-arrival timestamp arithmetic.
    return args.number<U64>(1,INT64_MAX/8192/1000)*1000;
}

bool one_gpu() {
    const auto env=std::getenv("CUDA_VISIBLE_DEVICES");
    std::string_view uuid=env ? env : "";
    if (!uuid.starts_with("GPU-") || uuid.size()!=40) return false;
    for (std::size_t i=4; i<uuid.size(); ++i) {
        const bool split=i==12 || i==17 || i==22 || i==27;
        if (split ? uuid[i]!='-' : std::string_view("0123456789abcdefABCDEF").find(uuid[i])==uuid.npos)
            return false;
    }
    return true;
}

Mode parse_mode(std::string_view mode) {
    if (mode=="throughput") return Mode::throughput;
    if (mode=="latency") return Mode::latency;
    if (mode=="strict") return Mode::strict;
    throw std::invalid_argument("--mode expects throughput, latency or strict");
}

Shape parse_shape(std::string_view text) {
    const auto pos=text.find('x');
    if (pos==text.npos) throw std::invalid_argument("--shape expects ROWSxCOLS");
    constexpr std::size_t limit=1u<<28;
    const auto rows=cli::integer<std::size_t>("--shape",text.substr(0,pos),1,limit);
    const auto cols=cli::integer<std::size_t>("--shape",text.substr(pos+1),1,limit);
    if (rows>limit/cols) throw std::invalid_argument("--shape exceeds 2^28 elements");
    return {rows,cols};
}

bool schedule_option(cli::Arguments& args, Goal& g) {
    const auto key=args.key();
    if (key=="--latency-us") g.latency_ns=nanos(args);
    else if (key=="--deadline-us") g.deadline_ns=nanos(args);
    else if (key=="--period-us") g.period_ns=nanos(args);
    else if (key=="--burst") g.burst=args.number(1,256);
    else if (key=="--repeats") g.repeats=args.number(2,16);
    else if (key=="--background-period-us") g.background_period_ns=nanos(args);
    else if (key=="--min-background-per-second") g.min_background_per_second=args.number<U64>(1);
    else if (key=="--concurrency") g.concurrency=args.number(1,256);
    else if (key=="--samples") g.samples=args.number(2,4096);
    else if (key=="--expected-calls") g.expected_calls=args.number<U64>(1,INT64_MAX);
    else if (key=="--warmup") g.warmup=args.number(1,4096);
    else return false;
    return true;
}

bool resource_option(cli::Arguments& args, Goal& g) {
    const auto key=args.key();
    if (key=="--max-work") g.max_work=args.number<U64>(1);
    else if (key=="--max-dma-bytes") g.max_dma_bytes=args.number<U64>(1);
    else if (key=="--device-bytes") g.device_bytes=args.number<std::size_t>(1);
    else if (key=="--pinned-bytes") g.pinned_bytes=args.number<std::size_t>(1);
    else if (key=="--arena-bytes") g.arena_bytes=args.number<std::size_t>(1);
    else if (key=="--prepare-arena-bytes") g.prepare_arena_bytes=args.number<std::size_t>(1);
    else if (key=="--slot-bytes") g.slot_bytes=args.number<std::size_t>(1);
    else if (args.flag("--affinity")) g.affinity=true;
    else if (args.flag("--async")) g.async=true;
    else if (args.flag("--cuda-idle")) g.cuda_idle=true;
    else if (args.flag("--require-split")) g.require_split=true;
    else if (args.flag("--background")) g.background=true;
    else if (args.flag("--require-rt-kernel")) g.require_rt_kernel=true;
    else return false;
    return true;
}

void validate_goal(Goal& g) {
    if (g.mode==Mode::strict && !g.deadline_ns)
        throw std::invalid_argument("--mode strict requires --deadline-us");
    if (g.cpu_threads>1 && !g.cpu_tiles)
        throw std::invalid_argument("--cpu-threads above 1 conflicts with --no-cpu-tiles");
    if (g.require_key.empty()!=g.require_route.empty())
        throw std::invalid_argument("supply --require-key and --require-route together");
    if (!g.fixed_arrivals() && (g.burst!=1 || g.repeats!=2 || g.background_period_ns || g.min_background_per_second))
        throw std::invalid_argument("--burst, --repeats and background rate options need both --deadline-us and --period-us");
    if (g.background_period_ns || g.min_background_per_second) g.background=true;
}

void validate_cuda(const Args& a, bool device_specified) {
    const auto& g=a.goal;
    if (a.probes.empty()!=a.digest.empty() || (!a.probes.empty() && (!g.cuda_idle || g.auto_device || g.background)))
        throw std::invalid_argument("external CUDA probes require --cuda-probes, --payload-sha256, --cuda-idle and no --device auto or background work");
    if (device_specified && !g.auto_device && g.cuda_idle)
        throw std::invalid_argument("--device cpu conflicts with --cuda-idle");
    if (g.require_split && !g.cuda_idle)
        throw std::invalid_argument("--require-split requires --cuda-idle");
    const auto gpu=std::getenv("CUDA_VISIBLE_DEVICES");
    if (g.cuda_idle && !one_gpu() && (!g.auto_device || g.require_split || g.specialized_rows || (gpu && *gpu)))
        throw std::invalid_argument("--cuda-idle requires CUDA_VISIBLE_DEVICES set to one full idle GPU UUID");
}

void validate_outputs(const Args& a) {
    auto destination=[](const Path& p) {
        return std::filesystem::weakly_canonical(std::filesystem::absolute(p));
    };
    if ((!a.output.empty() && std::filesystem::exists(a.output)) ||
        (!a.trace.empty() && std::filesystem::exists(a.trace)) ||
        (!a.output.empty() && !a.trace.empty() && destination(a.output)==destination(a.trace)))
        throw std::invalid_argument("choose distinct new OUTPUT.f32 and --trace files");
}

Args parse(int argc, char** argv) {
    if (argc<2) throw std::invalid_argument(std::string(usage));
    if (std::string_view(argv[1]).starts_with("--"))
        throw std::invalid_argument("supply MODEL.axir before options, see --help");
    Args a;
    a.model=argv[1];
    auto& g=a.goal;
    int i=2;
    auto positional=[&]{return i<argc && !std::string_view(argv[i]).starts_with("--");};
    if (positional()) {
        a.input=argv[i++];
        if (!positional()) throw std::invalid_argument("supply input and output together");
        a.output=argv[i++];
        if (a.input.empty() || a.output.empty()) throw std::invalid_argument("empty data path");
    }
    cli::Arguments args(argc,argv,i);
    while (args.next()) {
        const auto key=args.key();
        if (key=="--device") {
            const auto device=args.value();
            if (device=="auto") g.auto_device=true;
            else if (device!="cpu") throw std::invalid_argument("--device expects cpu or auto, CUDA requires --cuda-idle");
        } else if (key=="--cpu-threads") g.cpu_threads=args.number(1,16);
        else if (args.flag("--no-optimize")) g.optimize=false;
        else if (args.flag("--no-cpu-tiles")) g.cpu_tiles=false;
        else if (args.flag("--specialized-rows")) g.specialized_rows=true;
        else if (key=="--mode") g.mode=parse_mode(args.value());
        else if (key=="--shape") g.input=parse_shape(args.value());
        else if (key=="--require-key") g.require_key=args.digest();
        else if (key=="--require-route") g.require_route=args.value();
        else if (key=="--payload-sha256") a.digest=args.digest();
        else if (key=="--cuda-probes") a.probes=args.value();
        else if (key=="--canaries") a.canaries=args.value();
        else if (key=="--profiles") g.profiles=args.value();
        else if (key=="--profiling") {
            const auto mode=args.value();
            if (mode=="auto") g.profiling=Profiling::automatic;
            else if (mode=="qualify") g.profiling=Profiling::qualify;
            else if (mode!="standard") throw std::invalid_argument("--profiling expects standard, auto or qualify");
        } else if (key=="--prepare-budget-ms")
            g.prepare_budget=std::chrono::milliseconds(args.number(1,3600000));
        else if (key=="--ttl-seconds") g.ttl_seconds=args.number(1,604800);
        else if (key=="--trace") a.trace=args.value();
        else if (key=="--contention") g.contention=args.value();
        else if (!schedule_option(args,g) && !resource_option(args,g)) args.unknown();
    }
    if (args.seen("--prepare-budget-ms") && g.profiling!=Profiling::automatic)
        throw std::invalid_argument("--prepare-budget-ms requires --profiling auto");
    validate_goal(g);
    if (!a.canaries.empty() && !a.probes.empty())
        throw std::invalid_argument("--canaries cannot replace --cuda-probes");
    validate_cuda(a,args.seen("--device"));
    validate_outputs(a);
    return a;
}

std::vector<float> read_input(const Path& path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    const auto n=f.tellg();
    if (n<=0 || n>(1u<<30) || n%sizeof(float)) throw std::invalid_argument("invalid FP32 input length");
    std::vector<float> x(std::size_t(n)/sizeof(float));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(x.data()),n) || f.peek()!=EOF ||
        !std::ranges::all_of(x,[](float v){return std::isfinite(v);}))
        throw std::invalid_argument("expected a finite packed FP32 input");
    return x;
}

void save(const Path& path, auto write) {
    if (path.empty()) return;
    std::ofstream out(path,std::ios::binary|std::ios::noreplace);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    write(out);
    out.close();
}

const char* reason(axon::status code) {
    switch (code) {
    case axon::status::busy: return "session busy";
    case axon::status::expired: return "request expired";
    case axon::status::denied: return "request denied";
    case axon::status::cancelled: return "request cancelled";
    case axon::status::unavailable: return "session unavailable";
    case axon::status::closed: return "session closed";
    case axon::status::invalid: return "invalid request";
    default: return "session execution error";
    }
}

// Linux VmHWM avoids inheriting the launcher's peak RSS across exec.
std::size_t peak_rss_kib() {
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key) {
        std::size_t value{};
        if (key=="VmHWM:" && status >> value) return value;
        status.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
    }
    return 0; // unavailable
}

U64 elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
} // namespace

int main(int argc, char** argv) try {
    if (cli::help(argc,argv)) {
        std::cout << usage;
        return 0;
    }
    const auto a=parse(argc,argv);
    const bool synthetic=a.input.empty();
    auto x=synthetic ? std::vector<float>{} : read_input(a.input);
    auto canaries=a.canaries.empty() ? std::vector<float>{} : read_input(a.canaries);
    const auto begin=Clock::now();
    // The optional input is the subsequent user request. Calibration in
    // external-reference mode always uses the deterministic probe pair.
    auto session=!a.probes.empty() ?
        Session::prepare_cuda_checked(a.model,a.goal,a.digest,read_input(a.probes)) :
        !canaries.empty() ? Session::prepare_family(a.model,canaries,a.goal) :
        synthetic ? Session::prepare(a.model,a.goal) : Session::prepare(a.model,x,a.goal);
    const auto prepare=elapsed(begin);
    if (synthetic) {
        x.resize(session.input().size());
        for (std::size_t i=0; i<x.size(); ++i) x[i]=float(int(i%31)-15)/16.f;
    }
    std::vector<float> y(session.output().size());
    const bool shared=a.goal.async && axon::task::allowed_cpus().size()==1;
    bool late=false, delivery_late=false;
    double sum{};
    U64 queue{}, service{}, delivery{};
    const auto start=Clock::now();
    if (a.goal.async) {
        auto ticket=session.try_submit(x);
        if (!ticket) throw std::runtime_error(reason(ticket.error().reason));
        for (;;) {
            auto done=session.try_consume([&](std::span<const float> data) noexcept {
                if (data.size()!=y.size()) return false;
                std::ranges::copy(data,y.begin());
                sum=std::accumulate(y.begin(),y.end(),0.);
                return std::isfinite(sum);
            });
            if (!done) {
                if (done.error()!=axon::status::busy) throw std::runtime_error(reason(done.error()));
                if (shared) std::this_thread::sleep_for(std::chrono::microseconds(1));
                else std::this_thread::yield();
                continue;
            }
            if (done->ticket!=*ticket || done->uncertain) throw std::runtime_error("uncertain completion");
            if (!done->outcome) throw std::runtime_error(reason(done->outcome.error().reason));
            queue=done->queue_ns;
            service=done->service_ns;
            late=done->late;
            delivery=done->elapsed_ns;
            delivery_late=done->delivery_late;
            break;
        }
    } else {
        session.run(x,y);
        sum=std::accumulate(y.begin(),y.end(),0.);
    }
    const auto ns=elapsed(start);
    if (!std::isfinite(sum)) throw std::runtime_error("non-finite output");
    const bool miss=late || delivery_late || (a.goal.deadline_ns && ns>=a.goal.deadline_ns);
    if (miss && a.goal.mode==Mode::strict)
        throw std::runtime_error("strict consumption late, discarded output");
    save(a.trace,[&](auto& out) { session.write_trace(out); });
    save(a.output,[&](auto& out) { out.write(reinterpret_cast<const char*>(y.data()),y.size()*sizeof(float)); });
    std::cout << std::boolalpha << std::setprecision(17)
              << R"({"prepare_ns":)" << prepare << R"(,"request_ns":)" << ns
              << R"(,"rss_kib":)" << peak_rss_kib()
              << R"(,"checksum":)" << sum << R"(,"synthetic":)" << synthetic
              << R"(,"async":)" << a.goal.async << R"(,"queued":)" << session.queued()
              << R"(,"qualified":)" << (a.goal.fixed_arrivals() ? "true" : "null")
              << R"(,"deadline_miss":)" << miss
              << R"(,"trace_written":)" << !a.trace.empty();
    if (a.goal.async)
        std::cout << R"(,"queue_ns":)" << queue << R"(,"service_ns":)" << service
                  << R"(,"worker_late":)" << late << R"(,"delivery_late":)" << delivery_late
                  << R"(,"delivery_ns":)" << delivery;
    std::cout << R"(,"explain":)" << session.explain() << "}\n";
} catch (const axon::inference::NotQualified& e) {
    std::cout << R"({"qualified":false,"explain":)" << e.explain() << "}\n";
    std::cerr << "axon_infer_session: " << e.what() << '\n';
    return 2;
} catch (const std::exception& e) {
    std::cerr << "axon_infer_session: " << e.what() << '\n';
    return 1;
}
