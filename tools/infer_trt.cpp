// Compare the same TensorRT slot with separate copies and a single-stream
// pinned request. A resident run is reported separately from host latency.
#include <axon/inference_tensorrt.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
using Ns=std::uint64_t;
using Buffer=std::vector<float>;
constexpr double absolute_tolerance=2e-5, relative_tolerance=1e-4;
constexpr std::size_t pinned_limit=256u<<20;
constexpr auto usage="usage: axon_infer_trt MODEL.plan PLAN_SHA256 INPUT.f32 REFERENCE.f32 "
                     "--cuda-idle [--warmup N] [--repeats N] [--rounds N]";

struct Config {
    unsigned warmup=10, repeats=100, rounds=2;
};

Config parse(int argc, char** argv) {
    if (argc<6) throw std::invalid_argument(usage);
    const std::string_view digest=argv[2];
    if (digest.size()!=64 || digest.find_first_not_of("0123456789abcdef")!=digest.npos)
        throw std::invalid_argument("expected lowercase SHA-256 of a trusted plan");
    Config c;
    bool idle=false, warmup=false, repeats=false, rounds=false;
    for (int i=5; i<argc; ++i) {
        std::string_view arg=argv[i];
        auto count=[&](unsigned low, unsigned high) {
            if (++i==argc) throw std::invalid_argument("missing count");
            std::string_view text=argv[i];
            unsigned value{};
            auto end=text.data()+text.size();
            auto parsed=std::from_chars(text.data(),end,value);
            if (parsed.ec!=std::errc{} || parsed.ptr!=end || value<low || value>high)
                throw std::invalid_argument("invalid benchmark count");
            return value;
        };
        if (arg=="--cuda-idle" && !idle) idle=true;
        else if (arg=="--warmup" && !warmup) { c.warmup=count(0,100000); warmup=true; }
        else if (arg=="--repeats" && !repeats) { c.repeats=count(1,1000000); repeats=true; }
        else if (arg=="--rounds" && !rounds) { c.rounds=count(1,1000); rounds=true; }
        else throw std::invalid_argument("unknown or duplicate benchmark option");
    }
    if (!idle) throw std::invalid_argument("explicit --cuda-idle required");
    if (c.repeats>1000000/c.rounds || c.warmup>1000000/c.rounds)
        throw std::invalid_argument("too many samples");
    if (!std::filesystem::is_regular_file(argv[1]) || !std::filesystem::file_size(argv[1]))
        throw std::invalid_argument("expected nonempty plan file");
    return c;
}

Buffer read_f32(const std::filesystem::path& path, std::size_t limit) {
    if (!std::filesystem::is_regular_file(path)) throw std::invalid_argument("expected FP32 file");
    const auto bytes=std::filesystem::file_size(path);
    if (!bytes || bytes%sizeof(float) || bytes>limit)
        throw std::invalid_argument("invalid FP32 extent or pinned budget exceeded");
    Buffer result(bytes/sizeof(float));
    std::ifstream file(path,std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(result.data()),bytes) || file.peek()!=EOF ||
        !std::ranges::all_of(result,[](float v){return std::isfinite(v);}))
        throw std::invalid_argument("expected finite packed FP32 data");
    return result;
}

Ns elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

std::size_t peak_rss() {
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status>>key) {
        std::size_t value{};
        if (key=="VmHWM:" && status>>value) return value;
        status.ignore(std::numeric_limits<std::streamsize>::max(),'\n');
    }
    throw std::runtime_error("VmHWM unavailable");
}

enum Route { segmented, pinned, resident };
struct Stats {
    std::vector<Ns> samples;
    Ns first{};
    std::size_t rss{};
    double checksum{}, max_error{};
    void print(std::size_t x, std::size_t y, bool device_only) {
        std::ranges::sort(samples);
        auto q=[&](unsigned p){ return samples[(samples.size()*p-1)/1000]; };
        std::cout << R"({"scope":")" << (device_only ? "resident_run_and_sync" : "pinned_to_host_checksum")
                  << R"(","first_ns":)" << first << R"(,"samples":)" << samples.size()
                  << R"(,"p50_ns":)" << q(500) << R"(,"p95_ns":)" << q(950)
                  << R"(,"p99_ns":)" << q(990) << R"(,"p999_ns":)" << q(999)
                  << R"(,"max_ns":)" << samples.back() << R"(,"rss_kib":)" << rss
                  << R"(,"h2d_bytes":)" << (device_only ? 0 : x)
                  << R"(,"d2h_bytes":)" << (device_only ? 0 : y)
                  << R"(,"untimed_validation_d2h_bytes":)" << (device_only ? y : 0)
                  << R"(,"checksum":)" << checksum << R"(,"max_abs_error":)" << max_error << '}';
    }
};
} // namespace

int main(int argc, char** argv) try {
    if (argc==2 && std::string_view(argv[1])=="--help") {
        std::cout << usage << "\nUse only a trusted plan on one authorized idle CUDA device.\n"
                  << "Defaults are 10 warmups and 100 samples per route in each of 2 rounds.\n"
                  << "The two host routes alternate order. Resident timing excludes host transfers and consumption.\n";
        return 0;
    }
    const auto c=parse(argc,argv);
    const auto x=read_f32(argv[3],pinned_limit);
    const auto ref=read_f32(argv[4],pinned_limit-x.size()*sizeof(float));
    const auto start=Clock::now();
    auto slot=axon::inference::TensorRTSlot::load(argv[1],argv[2]);
    const auto load_ns=elapsed(start);
    auto ctx=slot.arrays();
    auto device_x=slot.input(), device_y=slot.output();
    auto host=[&](const axon::Array& device, std::size_t count) {
        auto d=device.descriptor();
        if (d.device<0 || d.precision!=32 || d.complex_data || d.stride!=d.columns ||
            !d.rows || count%d.rows || d.columns!=count/d.rows || d.bytes!=count*sizeof(float))
            throw std::invalid_argument("tensor file must match packed FP32 plan binding");
        d.device=-1;
        return ctx.empty(d,true);
    };
    auto pinx=host(device_x,x.size()), piny=host(device_y,ref.size());
    int status;
    auto write=pinx.try_write(status);
    if (!write) throw std::runtime_error("cannot acquire pinned input");
    std::memcpy(write.data(),x.data(),x.size()*sizeof(float));
    write.commit();
    std::array<Stats,3> stats;
    for (auto& s : stats) s.samples.reserve(c.rounds*c.repeats);
    const auto prepare_ns=elapsed(start);

    auto sample=[&](Route route, Stats& s) {
        const auto generation=piny.generation(), produced=device_y.generation();
        const auto begin=Clock::now();
        if (route==segmented) {
            ctx.copy(pinx,device_x);
            slot.run();
            ctx.copy(device_y,piny);
        } else if (route==pinned) slot.run_pinned(pinx,piny);
        else slot.run();
        const auto device_ns=route==resident ? elapsed(begin) : 0;
        if (route==resident) ctx.copy(device_y,piny);
        auto read=piny.try_read();
        if (!read || read.bytes().size()!=ref.size()*sizeof(float))
            throw std::runtime_error("cannot acquire pinned output");
        std::span<const float> y(reinterpret_cast<const float*>(read.bytes().data()),ref.size());
        s.checksum=std::accumulate(y.begin(),y.end(),0.);
        const auto ns=route==resident ? device_ns : elapsed(begin);
        // Every first call, warmup and sample is verified outside its timer.
        if (piny.generation()!=generation+1 || device_y.generation()!=produced+1 || !std::isfinite(s.checksum))
            throw std::runtime_error("invalid output generation or checksum");
        for (std::size_t i=0; i<y.size(); ++i) {
            const double error=std::abs(double(y[i])-ref[i]);
            if (!std::isfinite(error) || error>absolute_tolerance+relative_tolerance*std::abs(ref[i]))
                throw std::runtime_error("TensorRT output parity failure");
            s.max_error=std::max(s.max_error,error);
        }
        return ns;
    };
    for (unsigned round=0; round<c.rounds; ++round) {
        std::array order{segmented,pinned,resident};
        if (round%2) std::swap(order[0],order[1]);
        for (auto route : order) {
            auto& s=stats[route];
            if (route==resident) ctx.copy(pinx,device_x);
            if (!round) s.first=sample(route,s);
            for (unsigned i=0; i<c.warmup; ++i) sample(route,s);
            for (unsigned i=0; i<c.repeats; ++i) s.samples.push_back(sample(route,s));
            s.rss=peak_rss();
        }
    }
    std::cout << std::setprecision(17) << R"({"load_ns":)" << load_ns
              << R"(,"prepare_ns":)" << prepare_ns << R"(,"rss_kib":)" << peak_rss()
              << R"(,"rss_scope":"process_high_water","deadline_guarantee":false)"
              << R"(,"rounds":)" << c.rounds << R"(,"warmup":)" << c.warmup
              << R"(,"repeats":)" << c.repeats << R"(,"atol":)" << absolute_tolerance
              << R"(,"rtol":)" << relative_tolerance
              << R"(,"diagnostics":)" << slot.diagnostics() << R"(,"routes":{)";
    constexpr std::array names{"segmented","pinned","resident"};
    for (auto route : {segmented,pinned,resident}) {
        if (route!=segmented) std::cout << ',';
        std::cout << '"' << names[route] << "\":";
        stats[route].print(pinx.descriptor().bytes,piny.descriptor().bytes,route==resident);
    }
    std::cout << "}}\n";
} catch (const std::exception& error) {
    std::cerr << "axon_infer_trt: " << error.what() << '\n';
    return 1;
}
