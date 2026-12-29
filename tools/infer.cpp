#include <axon/array.hpp>
#include <axon/inference.hpp>

#include <algorithm>
#include <charconv>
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

int number(std::string_view text, int low, int high) {
    int value{};
    auto [end,ec]=std::from_chars(text.data(),text.data()+text.size(),value);
    if (ec!=std::errc{} || end!=text.data()+text.size() || value<low || value>high)
        throw std::invalid_argument("invalid numeric argument");
    return value;
}

auto elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
} // namespace

int main(int argc, char** argv) try {
    if (argc<4) {
        std::cerr << "usage: axon_infer MODEL INPUT.f32 OUTPUT.f32 [WARMUP REPEATS [DEVICE]] [options]\n"
                  << "  --cpu-tile-rows=N [--cpu-threads=N] [--fuse-cpu] [--tune]\n"
                  << "  --fuse-cpu [--tune] | --replay --fuse-linear-bias --fuse-add-norm --compact-pointwise --warp-rows [--fp32-moments] --packed-views\n"
                  << "  --blas-lt [--lt-slot=N --lt-workspace-mib=N] | --duplex | --host-tokens=N\n"
                  << "  --profile-cuda | --activity | --lanes [--latency-sms=N] | --latency-polls=N\n"
                  << "  --device-bytes=N --pinned-bytes=N --arena-bytes=N --payload-sha256=HEX [--cuda-probes=FILE]\n";
        return 2;
    }
    axon::inference::Options o;
    bool activity=false;
    std::filesystem::path references;
    int warmup=0, repeats=1, i=4;
    auto positional=[&]{ return i<argc && !std::string_view(argv[i]).starts_with("--"); };
    if (positional()) {
        warmup=number(argv[i++],0,1000000);
        if (!positional()) throw std::invalid_argument("expected repeat count");
        repeats=number(argv[i++],1,1000000);
        if (positional()) o.device=number(argv[i++],-1,INT_MAX);
    }
    for (; i<argc; ++i) {
        std::string_view arg=argv[i];
        if (arg=="--activity") activity=true;
        else if (arg=="--fuse-cpu") o.fuse_cpu=true;
        else if (arg.starts_with("--cpu-tile-rows=")) o.cpu_tile_rows=number(arg.substr(16),1,INT_MAX);
        else if (arg.starts_with("--cpu-threads=")) o.cpu_threads=number(arg.substr(14),1,16);
        else if (arg=="--tune") o.tune=true;
        else if (arg=="--replay") o.replay=true;
        else if (arg=="--profile-cuda") o.profile_cuda=true;
        else if (arg=="--duplex") o.duplex=true;
        else if (arg=="--blas-lt") o.flags|=axon::cuda_options::blas_lt;
        else if (arg=="--fuse-linear-bias") o.flags|=axon::cuda_options::fuse_linear_bias;
        else if (arg=="--compact-pointwise") o.flags|=axon::cuda_options::compact_pointwise;
        else if (arg=="--warp-rows") o.flags|=axon::cuda_options::warp_rows;
        else if (arg=="--fp32-moments") o.flags|=axon::cuda_options::fp32_moments;
        else if (arg=="--packed-views") o.flags|=axon::cuda_options::packed_views;
        else if (arg=="--fuse-add-norm") o.flags|=axon::cuda_options::fuse_add_norm;
        else if (arg.starts_with("--host-tokens=")) o.host_tokens=number(arg.substr(14),0,INT_MAX);
        else if (arg=="--lanes") o.lanes=true;
        else if (arg.starts_with("--lt-slot=")) o.lt_slot=number(arg.substr(10),1,8);
        else if (arg.starts_with("--lt-workspace-mib=")) o.lt_workspace_mib=number(arg.substr(19),0,32);
        else if (arg.starts_with("--latency-sms=")) o.latency_sms=number(arg.substr(14),1,INT_MAX);
        else if (arg.starts_with("--latency-polls=")) o.latency_polls=number(arg.substr(16),0,256);
        else if (arg.starts_with("--device-bytes=")) o.device_bytes=number(arg.substr(15),1,INT_MAX);
        else if (arg.starts_with("--pinned-bytes=")) o.pinned_bytes=number(arg.substr(15),1,INT_MAX);
        else if (arg.starts_with("--arena-bytes=")) o.arena_limit=number(arg.substr(14),0,INT_MAX);
        else if (arg.starts_with("--cuda-probes=")) {
            if (!references.empty() || arg.size()==14) throw std::invalid_argument("expected one CUDA probe file");
            references=arg.substr(14);
        } else if (arg.starts_with("--payload-sha256=")) {
            o.expected_payload_sha256=arg.substr(17);
            if (o.expected_payload_sha256.size()!=64) throw std::invalid_argument("expected a SHA-256 digest");
        } else throw std::invalid_argument("unknown inference option");
    }
    if (activity && (o.device<0 || o.duplex || o.profile_cuda))
        throw std::invalid_argument("activity requires an isolated CUDA process without duplex or stream timing");
#ifndef AXON_INFERENCE_ACTIVITY
    if (activity) throw std::invalid_argument("CUPTI inference support not built");
#endif
    if (std::filesystem::exists(argv[3]) && (std::filesystem::equivalent(argv[1],argv[3]) ||
                                            std::filesystem::equivalent(argv[2],argv[3])))
        throw std::invalid_argument("output must be a separate file");

    const auto start=Clock::now();
    auto engine=[&]{
        using axon::inference::Engine;
        if (references.empty()) return Engine::load(argv[1],o);
        if (o.device<0 || o.expected_payload_sha256.empty() ||
            (std::filesystem::exists(argv[3]) && std::filesystem::equivalent(references,argv[3])))
            throw std::invalid_argument("CUDA probes require a device, payload digest and separate output");
        const auto bytes=std::filesystem::file_size(references);
        if (!bytes || bytes%(2*sizeof(float)) || bytes>(1ull<<31))
            throw std::invalid_argument("invalid reference extent");
        std::vector<float> refs(bytes/sizeof(float));
        std::ifstream file(references,std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(refs.data()),bytes) || file.peek()!=EOF)
            throw std::invalid_argument("invalid reference file");
        return Engine::load_cuda_checked(argv[1],o,refs);
    }();
    std::vector<float> input(engine.input().size()), output(engine.output().size());
    const auto prepare=elapsed(start);
    std::ifstream in(argv[2],std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(input.data()),input.size()*sizeof(float)) || in.peek()!=EOF)
        throw std::invalid_argument("input file must exactly match model extent");

    double checksum{};
    auto run=[&] {
        const auto begin=Clock::now();
        engine.run(input,output);
        checksum=std::accumulate(output.begin(),output.end(),0.);
        if (!std::isfinite(checksum)) throw std::runtime_error("non-finite output");
        return elapsed(begin);
    };
    const auto first=run();
    for (int j=0; j<warmup; ++j) run();
    std::vector<std::int64_t> samples(repeats);
    for (auto& t : samples) t=run();
    std::ranges::sort(samples);
    auto percentile=[&](int p){ return samples[(p*repeats+999)/1000-1]; };
    const auto rss=peak_rss_kib();
    std::string capture="null";
#ifdef AXON_INFERENCE_ACTIVITY
    if (activity) capture=profile_activity(engine,input,output);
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
