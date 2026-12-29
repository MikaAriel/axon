#include <axon/inference_session.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace axon::inference;
using Clock = axon::clock;
using Path = std::filesystem::path;
using U64 = std::uint64_t;
constexpr std::string_view usage =
    "usage: axon_infer_session MODEL.axir [INPUT.f32 OUTPUT.f32] [options]\n"
    "  --device cpu|auto --cpu-threads N --no-cpu-tiles (CUDA needs --cuda-idle)\n"
    "  --shape ROWSxCOLS --mode throughput|latency|strict\n"
    "  --latency-us N --deadline-us N --period-us N --concurrency N --async\n"
    "  --burst N --repeats N --background-period-us N --min-background-per-second N\n"
    "  --samples N --warmup N --profiles DIR --ttl-seconds N --trace FILE\n"
    "  --affinity --contention LABEL --background --require-rt-kernel\n"
    "  --cuda-idle --require-split --max-work N --max-dma-bytes N\n"
    "  --cuda-idle --payload-sha256 HEX --cuda-probes FILE (qualify on two fixed probes)\n"
    "  --require-key SHA256 --require-route NAME\n"
    "  --device-bytes N --pinned-bytes N --arena-bytes N --slot-bytes N\n"
    "Omit both data files for a synthetic request. Output files must be new.\n"
    "Specify both deadline and period to qualify fixed arrivals. Each period starts\n"
    "a burst (default 1 request). Qualification defaults to 2 repeats. Either\n"
    "background rate option enables background work. Exit 2 means unqualified.\n";

struct Args {
    Goal goal;
    Path model, input, output, trace, probes;
    std::string digest;
};

template<class T> T number(std::string_view text, bool allow_zero=false) {
    T value{};
    const auto end=text.data()+text.size();
    const auto p=std::from_chars(text.data(),end,value);
    if (p.ptr!=end || p.ec!=std::errc{} || (!value && !allow_zero))
        throw std::invalid_argument("invalid numeric argument");
    return value;
}

U64 nanos(std::string_view text) {
    auto us=number<U64>(text);
    if (us>U64(std::chrono::nanoseconds::max().count())/1000)
        throw std::invalid_argument("microsecond interval too large");
    return us*1000;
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

Args parse(int argc, char** argv) {
    if (argc<2) throw std::invalid_argument(std::string(usage));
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
    std::set<std::string_view> seen;
    while (i<argc) {
        std::string_view key=argv[i++];
        if (!seen.insert(key).second) throw std::invalid_argument("duplicate option");
        auto value=[&]() -> std::string_view {
            if (!positional() || !*argv[i]) throw std::invalid_argument("missing option value");
            return argv[i++];
        };
        if (key=="--device") {
            const auto device=value();
            if (device=="auto") g.auto_device=true;
            else if (device!="cpu") throw std::invalid_argument("expected cpu or auto");
        } else if (key=="--cpu-threads") g.cpu_threads=number<unsigned>(value());
        else if (key=="--no-cpu-tiles") g.cpu_tiles=false;
        else if (key=="--mode") {
            auto mode=value();
            if (mode=="throughput") g.mode=Mode::throughput;
            else if (mode=="latency") g.mode=Mode::latency;
            else if (mode=="strict") g.mode=Mode::strict;
            else throw std::invalid_argument("unsupported session mode");
        } else if (key=="--shape") {
            auto shape=value();
            auto pos=shape.find('x');
            if (pos==shape.npos) throw std::invalid_argument("expected ROWSxCOLS");
            g.input={number<std::size_t>(shape.substr(0,pos)),number<std::size_t>(shape.substr(pos+1))};
            if (g.input.rows>(1u<<28)/g.input.cols) throw std::invalid_argument("input shape too large");
        } else if (key=="--latency-us") g.latency_ns=nanos(value());
        else if (key=="--deadline-us") g.deadline_ns=nanos(value());
        else if (key=="--period-us") g.period_ns=nanos(value());
        else if (key=="--burst") g.burst=number<unsigned>(value());
        else if (key=="--repeats") g.repeats=number<unsigned>(value());
        else if (key=="--background-period-us") g.background_period_ns=nanos(value());
        else if (key=="--min-background-per-second") g.min_background_per_second=number<U64>(value());
        else if (key=="--concurrency") g.concurrency=number<unsigned>(value());
        else if (key=="--samples") g.samples=number<unsigned>(value());
        else if (key=="--warmup") g.warmup=number<unsigned>(value(),true);
        else if (key=="--require-key") g.require_key=value();
        else if (key=="--require-route") g.require_route=value();
        else if (key=="--payload-sha256") a.digest=value();
        else if (key=="--cuda-probes") a.probes=value();
        else if (key=="--profiles") g.profiles=value();
        else if (key=="--ttl-seconds") g.ttl_seconds=number<unsigned>(value());
        else if (key=="--trace") a.trace=value();
        else if (key=="--contention") g.contention=value();
        else if (key=="--max-work") g.max_work=number<U64>(value());
        else if (key=="--max-dma-bytes") g.max_dma_bytes=number<U64>(value());
        else if (key=="--device-bytes") g.device_bytes=number<std::size_t>(value());
        else if (key=="--pinned-bytes") g.pinned_bytes=number<std::size_t>(value());
        else if (key=="--arena-bytes") g.arena_bytes=number<std::size_t>(value());
        else if (key=="--slot-bytes") g.slot_bytes=number<std::size_t>(value());
        else if (key=="--affinity") g.affinity=true;
        else if (key=="--async") g.async=true;
        else if (key=="--cuda-idle") g.cuda_idle=true;
        else if (key=="--require-split") g.require_split=true;
        else if (key=="--background") g.background=true;
        else if (key=="--require-rt-kernel") g.require_rt_kernel=true;
        else throw std::invalid_argument("unknown session option");
    }
    if (g.background_period_ns || g.min_background_per_second) g.background=true;
    if (a.probes.empty()!=a.digest.empty() || (!a.probes.empty() && (!g.cuda_idle || g.background)))
        throw std::invalid_argument("external CUDA probes require a digest, idle CUDA and no background work");
    if (seen.contains("--device") && !g.auto_device && g.cuda_idle)
        throw std::invalid_argument("CPU device conflicts with idle CUDA permission");
    const auto gpu=std::getenv("CUDA_VISIBLE_DEVICES");
    if (g.cuda_idle && !one_gpu() && (!g.auto_device || g.require_split || (gpu && *gpu)))
        throw std::invalid_argument("set CUDA_VISIBLE_DEVICES to one full idle GPU UUID");
    auto destination=[](const Path& p) {
        return std::filesystem::weakly_canonical(std::filesystem::absolute(p));
    };
    if ((!a.output.empty() && std::filesystem::exists(a.output)) ||
        (!a.trace.empty() && std::filesystem::exists(a.trace)) ||
        (!a.output.empty() && !a.trace.empty() && destination(a.output)==destination(a.trace)))
        throw std::invalid_argument("choose distinct new output and trace files");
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
    if (argc==2 && std::string_view(argv[1])=="--help") {
        std::cout << usage;
        return 0;
    }
    const auto a=parse(argc,argv);
    const bool synthetic=a.input.empty();
    auto x=synthetic ? std::vector<float>{} : read_input(a.input);
    const auto begin=Clock::now();
    // The optional input is the subsequent user request. Calibration in
    // external-reference mode always uses the deterministic probe pair.
    auto session=!a.probes.empty() ?
        Session::prepare_cuda_checked(a.model,a.goal,a.digest,read_input(a.probes)) :
        synthetic ? Session::prepare(a.model,a.goal) : Session::prepare(a.model,x,a.goal);
    const auto prepare=elapsed(begin);
    if (synthetic) {
        x.resize(session.input().size());
        for (std::size_t i=0; i<x.size(); ++i) x[i]=float(int(i%31)-15)/16.f;
    }
    std::vector<float> y(session.output().size());
    const bool shared=a.goal.async && axon::task::allowed_cpus().size()==1;
    bool late=false;
    U64 queue{}, service{};
    const auto start=Clock::now();
    if (a.goal.async) {
        auto ticket=session.try_submit(x);
        if (!ticket) throw std::runtime_error(reason(ticket.error().reason));
        for (;;) {
            auto done=session.try_take();
            if (!done) {
                if (done.error()!=axon::status::busy) throw std::runtime_error(reason(done.error()));
                if (shared) std::this_thread::sleep_for(std::chrono::microseconds(1));
                else std::this_thread::yield();
                continue;
            }
            if (done->ticket!=*ticket || done->uncertain) throw std::runtime_error("uncertain completion");
            if (!done->outcome) throw std::runtime_error(reason(done->outcome.error().reason));
            auto data=done->outcome->values();
            if (data.size()!=y.size()) throw std::runtime_error("output extent mismatch");
            std::ranges::copy(data,y.begin());
            queue=done->queue_ns;
            service=done->service_ns;
            late=done->late;
            break;
        }
    } else session.run(x,y);
    const auto sum=std::accumulate(y.begin(),y.end(),0.);
    const auto ns=elapsed(start);
    if (!std::isfinite(sum)) throw std::runtime_error("non-finite output");
    save(a.trace,[&](auto& out) { session.write_trace(out); });
    save(a.output,[&](auto& out) { out.write(reinterpret_cast<const char*>(y.data()),y.size()*sizeof(float)); });
    std::cout << std::boolalpha << std::setprecision(17)
              << R"({"prepare_ns":)" << prepare << R"(,"request_ns":)" << ns
              << R"(,"rss_kib":)" << peak_rss_kib()
              << R"(,"checksum":)" << sum << R"(,"synthetic":)" << synthetic
              << R"(,"async":)" << a.goal.async << R"(,"queued":)" << session.queued()
              << R"(,"qualified":)" << (a.goal.fixed_arrivals() ? "true" : "null")
              << R"(,"deadline_miss":)" << (a.goal.deadline_ns && ns>=a.goal.deadline_ns)
              << R"(,"trace_written":)" << !a.trace.empty();
    if (a.goal.async)
        std::cout << R"(,"queue_ns":)" << queue << R"(,"service_ns":)" << service
                  << R"(,"worker_late":)" << late;
    std::cout << R"(,"explain":)" << session.explain() << "}\n";
} catch (const axon::inference::NotQualified& e) {
    std::cout << R"({"qualified":false,"explain":)" << e.explain() << "}\n";
    std::cerr << "axon_infer_session: " << e.what() << '\n';
    return 2;
} catch (const std::exception& e) {
    std::cerr << "axon_infer_session: " << e.what() << '\n';
    return 1;
}
