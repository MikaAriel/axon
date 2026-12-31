#include <axon/array.hpp>
#include <axon/inference.hpp>

#include "inference_cli.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#ifdef AXON_INFERENCE_ACTIVITY
#include "inference_activity.hpp"
#endif

namespace {
using Clock=std::chrono::steady_clock;

// Linux getrusage may include the launcher's high-water mark across exec.
std::size_t peak_rss_kib() {
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key) {
        std::size_t value;
        if (key=="VmHWM:" && status >> value) return value;
        status.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
    }
    throw std::runtime_error("cannot read VmHWM");
}

constexpr std::string_view usage=R"(usage: axon_infer MODEL.axir INPUT.f32 OUTPUT.f32 [options]
  Run a static FP32 model and print JSON timings. INPUT and OUTPUT are packed
  row-major FP32 files. A separate existing OUTPUT file will be overwritten.

  --device cpu|cuda:N   Default cpu. Choose only an authorized idle CUDA ordinal.
                        This runner does not check GPU availability or reservations.
  --warmup N            Untimed calls after the first call (default 0)
  --repeats N           Timed calls including output consumption (default 1)
  --payload-sha256 HEX  Check a trusted AXIR payload digest before execution
  --arena-bytes N       Limit temporary storage
  --prepare-arena-bytes N  Limit combined reference and serving arenas

CPU
  --fuse-cpu  [--cpu-panel 16|32|64]  --cpu-tile-rows N  --cpu-threads N (1..16, >1 needs tiles)
  --tune      Compare the requested CPU candidate against the baseline
CUDA
  --single-wait  --fuse-mlp
  --replay  --fuse-linear-bias  --fuse-add-norm  --compact-pointwise
  --warp-rows [--fp32-moments]  --packed-views  --specialized-rows  --host-tokens N
  --blas-lt [--lt-slot N --lt-workspace-mib N]  --duplex  --lanes
  --latency-sms N  --latency-polls N  --device-bytes N  --pinned-bytes N
  --profile-cuda  --activity  --cuda-probes FILE (requires --payload-sha256)

Attention
  --attention blocked|vectorized (CPU) | batched|fused|warp (CUDA, optional --replay)

Example
  axon_infer model.axir input.f32 result.f32 --device cpu --warmup 5 --repeats 100

Options accept --name value or --name=value. Legacy positional counts after
OUTPUT remain supported as WARMUP REPEATS [DEVICE], with -1 for CPU.
For measured route selection and deadlines, use axon_infer_session --help.
)";

auto elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

struct Config {
    axon::inference::Options engine;
    std::filesystem::path references;
    int warmup=0, repeats=1;
    bool activity=false;
};

void cuda_option(cli::Arguments& args, axon::inference::Options& o) {
    const auto key=args.key();
    if (args.flag("--replay")) o.replay=true;
    else if (args.flag("--single-wait")) o.single_wait=true;
    else if (args.flag("--fuse-mlp")) o.flags|=axon::cuda_options::fuse_mlp;
    else if (args.flag("--profile-cuda")) o.profile_cuda=true;
    else if (args.flag("--duplex")) o.duplex=true;
    else if (args.flag("--blas-lt")) o.flags|=axon::cuda_options::blas_lt;
    else if (args.flag("--fuse-linear-bias")) o.flags|=axon::cuda_options::fuse_linear_bias;
    else if (args.flag("--compact-pointwise")) o.flags|=axon::cuda_options::compact_pointwise;
    else if (args.flag("--warp-rows")) o.flags|=axon::cuda_options::warp_rows;
    else if (args.flag("--fp32-moments")) o.flags|=axon::cuda_options::fp32_moments;
    else if (args.flag("--specialized-rows")) o.flags|=axon::cuda_options::specialized_rows;
    else if (args.flag("--packed-views")) o.flags|=axon::cuda_options::packed_views;
    else if (args.flag("--fuse-add-norm")) o.flags|=axon::cuda_options::fuse_add_norm;
    else if (key=="--host-tokens") o.host_tokens=args.number(0,INT_MAX);
    else if (args.flag("--lanes")) o.lanes=true;
    else if (key=="--lt-slot") o.lt_slot=args.number(1,8);
    else if (key=="--lt-workspace-mib") o.lt_workspace_mib=args.number(0,32);
    else if (key=="--latency-sms") o.latency_sms=args.number(1,INT_MAX);
    else if (key=="--latency-polls") o.latency_polls=args.number(0,256);
    else args.unknown();
}

void validate(const Config& config, std::string_view cuda_option) {
    const auto& o=config.engine;
    if (o.device<0 && !cuda_option.empty())
        throw std::invalid_argument(std::string(cuda_option)+" requires --device cuda:N");
    if (o.cpu_threads>1 && !o.cpu_tile_rows)
        throw std::invalid_argument("--cpu-threads above 1 requires --cpu-tile-rows");
    if (o.tune && !o.fuse_cpu && !o.cpu_tile_rows)
        throw std::invalid_argument("--tune requires --fuse-cpu or --cpu-tile-rows");
    if (o.device>=0 && (o.fuse_cpu || o.cpu_tile_rows))
        throw std::invalid_argument("--fuse-cpu and --cpu-tile-rows require --device cpu");
    if ((o.flags & axon::cuda_options::fp32_moments) && !(o.flags & axon::cuda_options::warp_rows))
        throw std::invalid_argument("--fp32-moments requires --warp-rows");
    if ((o.lt_slot || o.lt_workspace_mib!=-1) && !(o.flags & axon::cuda_options::blas_lt))
        throw std::invalid_argument("--lt-slot and --lt-workspace-mib require --blas-lt");
    if (o.replay && (o.lanes || o.latency_sms || o.duplex || (o.flags & axon::cuda_options::blas_lt)))
        throw std::invalid_argument("--replay conflicts with --lanes, --latency-sms, --duplex or --blas-lt");
    if (config.activity && (o.device<0 || o.duplex || o.profile_cuda))
        throw std::invalid_argument("--activity requires an isolated CUDA process without --duplex or --profile-cuda");
#ifndef AXON_INFERENCE_ACTIVITY
    if (config.activity) throw std::invalid_argument("CUPTI inference support not built");
#endif
}

Config parse(int argc, char** argv) {
    Config config;
    auto& o=config.engine;
    cli::Arguments args(argc,argv,4);
    if (args.positional()) {
        config.warmup=args.legacy("--warmup",0,1000000);
        if (!args.positional()) throw std::invalid_argument("WARMUP needs REPEATS, or use --warmup N");
        config.repeats=args.legacy("--repeats",1,1000000);
        if (args.positional()) o.device=args.legacy("--device",-1,INT_MAX);
    }
    std::string_view cuda_key;
    while (args.next()) {
        const auto key=args.key();
        if (key=="--device") o.device=args.device();
        else if (key=="--warmup") config.warmup=args.number(0,1000000);
        else if (key=="--repeats") config.repeats=args.number(1,1000000);
        else if (args.flag("--activity")) config.activity=true;
        else if (args.flag("--fuse-cpu")) o.fuse_cpu=true;
        else if (key=="--cpu-panel") o.cpu_panel=args.number(16,64);
        else if (key=="--attention") {
            const auto name=args.value();
            using Algo=axon::inference::AttentionAlgorithm;
            if (name=="blocked") o.attention_algorithm=Algo::blocked;
            else if (name=="vectorized") o.attention_algorithm=Algo::vectorized;
            else if (name=="warp") o.attention_algorithm=Algo::warp;
            else if (name=="batched") o.attention_algorithm=Algo::batched;
            else if (name=="fused") o.attention_algorithm=Algo::fused;
            else throw std::invalid_argument("expected --attention blocked, vectorized, batched, fused or warp");
        }
        else if (key=="--cpu-tile-rows") o.cpu_tile_rows=args.number(1,INT_MAX);
        else if (key=="--cpu-threads") o.cpu_threads=args.number(1,16);
        else if (args.flag("--tune")) o.tune=true;
        else if (key=="--device-bytes") o.device_bytes=args.number(1,INT_MAX);
        else if (key=="--pinned-bytes") o.pinned_bytes=args.number(1,INT_MAX);
        else if (key=="--arena-bytes") o.arena_limit=args.number(0,INT_MAX);
        else if (key=="--prepare-arena-bytes") o.prepare_arena_limit=args.number<std::size_t>(1);
        else if (key=="--cuda-probes") config.references=args.value();
        else if (key=="--payload-sha256") o.expected_payload_sha256=args.digest();
        else {
            cuda_option(args,o);
            // A zero host prefix keeps the ordinary CPU path valid.
            if (key!="--host-tokens" || o.host_tokens) cuda_key=key;
        }
    }
    validate(config,cuda_key);
    return config;
}
} // namespace

int main(int argc, char** argv) try {
    if (cli::help(argc,argv)) {
        std::cout << usage;
        return 0;
    }
    if (argc<4 || std::string_view(argv[1]).starts_with("--") ||
        std::string_view(argv[2]).starts_with("--") || std::string_view(argv[3]).starts_with("--")) {
        std::cerr << usage;
        return 2;
    }
    const auto config=parse(argc,argv);
    const auto& o=config.engine;
    const auto& references=config.references;
    const auto repeats=config.repeats;
    if (std::filesystem::exists(argv[3]) && (std::filesystem::equivalent(argv[1],argv[3]) ||
                                            std::filesystem::equivalent(argv[2],argv[3])))
        throw std::invalid_argument("output must be a separate file");

    const auto start=Clock::now();
    auto engine=[&]{
        using axon::inference::Engine;
        if (references.empty()) return Engine::load(argv[1],o);
        if (o.device<0 || o.expected_payload_sha256.empty() ||
            (std::filesystem::exists(argv[3]) && std::filesystem::equivalent(references,argv[3])))
            throw std::invalid_argument("--cuda-probes requires --device cuda:N, --payload-sha256 and separate output");
        const auto bytes=std::filesystem::file_size(references);
        if (!bytes || bytes%(2*sizeof(float)) || bytes>(1ull<<31))
            throw std::invalid_argument("invalid reference extent");
        std::vector<float> refs(bytes/sizeof(float));
        std::ifstream file(references,std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(refs.data()),bytes) || file.peek()!=EOF)
            throw std::invalid_argument("invalid reference file");
        return Engine::load_cuda_checked(argv[1],o,refs);
    }();
    std::vector<float> input(engine.input().size());
    auto output=engine.make_output();
    const auto prepare=elapsed(start);
    std::ifstream in(argv[2],std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(input.data()),input.size()*sizeof(float)) || in.peek()!=EOF)
        throw std::invalid_argument("INPUT.f32 must contain exactly "+std::to_string(input.size())+
                                    " FP32 values ("+std::to_string(input.size()*sizeof(float))+" bytes)");

    double checksum{};
    auto run=[&] {
        const auto begin=Clock::now();
        engine.run(input,output);
        checksum=std::accumulate(output.begin(),output.end(),0.);
        if (!std::isfinite(checksum)) throw std::runtime_error("non-finite output");
        return elapsed(begin);
    };
    const auto first=run();
    for (int j=0; j<config.warmup; ++j) run();
    std::vector<std::int64_t> samples(repeats);
    for (auto& t : samples) t=run();
    std::ranges::sort(samples);
    auto percentile=[&](int p){ return samples[(p*repeats+999)/1000-1]; };
    const auto rss=peak_rss_kib();
    std::string capture="null";
#ifdef AXON_INFERENCE_ACTIVITY
    if (config.activity) capture=profile_activity(engine,input,output);
#endif
    std::ofstream out(argv[3],std::ios::binary);
    out.write(reinterpret_cast<const char*>(output.data()),output.size()*sizeof(float));
    out.close();
    if (!out) throw std::runtime_error("cannot write inference output");
    std::cout << std::setprecision(17)
              << R"({"prepare_ns":)" << prepare << R"(,"first_ns":)" << first
              << R"(,"p50_ns":)" << percentile(500) << R"(,"p95_ns":)" << percentile(950)
              << R"(,"p99_ns":)" << percentile(990)
              << R"(,"p999_ns":)" << percentile(999) << R"(,"max_ns":)" << samples.back() << R"(,"rss_kib":)" << rss << R"(,"activity":)" << capture
              << R"(,"checksum":)" << checksum << R"(,"diagnostics":)" << engine.diagnostics() << "}\n";
} catch (const std::exception& error) {
    std::cerr << "axon_infer: " << error.what() << '\n';
    return 1;
}
