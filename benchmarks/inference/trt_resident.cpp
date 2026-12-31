// Single-process dataflow demonstration. Never merge these observations
// with the independently paired standalone TensorRT measurements.
#include "trt_resident.hpp"
#include <axon/inference_tensorrt.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace std::literals;
using Timer=std::chrono::steady_clock;

int main(int argc,char** argv) try {
    if (argc!=4 || argv[3]!="--cuda-idle"sv)
        throw std::invalid_argument("usage: axon_infer_trt_resident PLAN SHA256 --cuda-idle");
    const auto* gpu=std::getenv("CUDA_VISIBLE_DEVICES");
    const auto* enabled=std::getenv("AXON_TEST_CUDA");
    if (!enabled || enabled!="1"sv || !gpu || !std::string_view(gpu).starts_with("GPU-") ||
        std::string_view(gpu).size()!=40 || std::string_view(gpu).contains(','))
        throw std::runtime_error("set AXON_TEST_CUDA=1 and one authorized idle GPU UUID");
    auto slot=axon::inference::TensorRTSlot::load(argv[1],argv[2]);
    auto ctx=slot.arrays();
    const auto x=slot.input().descriptor(),y=slot.output().descriptor();
    auto raw=ctx.empty_host<float>(x.rows,x.columns,true);
    auto staged=ctx.empty_host<float>(y.rows,y.columns,true);
    auto resident=ctx.empty_host<float>(y.rows,y.columns,true);
    axon::bench::ResidentPipeline pipeline(slot);
    constexpr unsigned warmup=8, count=128;
    std::array<std::array<std::int64_t,count>,2> ns{};
    double checksum=0;
    for (unsigned i=0;i<warmup+count;++i) {
        int status;
        auto fill=raw.try_write(status);
        if (!fill) throw axon::NumericError(status,"unable to publish trial input");
        auto* p=static_cast<float*>(fill.data());
        for (std::size_t j=0;j<x.bytes/sizeof(float);++j)
            p[j]=float(int((j*37+i*13)%101)-50)/64;
        fill.commit();
        for (unsigned order=0;order<2;++order) {
            const unsigned route=(order+i)%2;
            const auto start=Timer::now();
            if (route) pipeline.resident(raw,resident);
            else pipeline.staged(raw,staged);
            auto result=(route ? resident : staged).try_read(status);
            if (!result) throw axon::NumericError(status,"unavailable result");
            const auto* values=reinterpret_cast<const float*>(result.bytes().data());
            double sum=0;
            for (std::size_t j=0;j<y.bytes/sizeof(float);++j) sum+=values[j];
            checksum+=sum;
            const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(Timer::now()-start);
            if (i>=warmup) ns[route][i-warmup]=elapsed.count();
        }
        auto a=staged.try_read(),b=resident.try_read();
        if (!a || !b || staged.generation()!=i+1 || resident.generation()!=i+1)
            throw std::runtime_error("missing output generation");
        const auto* ref=reinterpret_cast<const float*>(a.bytes().data());
        const auto* out=reinterpret_cast<const float*>(b.bytes().data());
        for (std::size_t j=0;j<y.bytes/sizeof(float);++j)
            if (!std::isfinite(ref[j]) || !std::isfinite(out[j]) ||
                std::abs(double(ref[j])-out[j])>2e-5+1e-4*std::abs(double(ref[j])))
                throw std::runtime_error("staged and resident output mismatch");
    }
    for (auto& samples:ns) std::ranges::sort(samples);
    // Payload counts derive from the rank-2 binding descriptors. TensorRT
    // calls the CUDA driver directly outside ArrayContext's traffic meter.
    const auto payload=x.bytes+y.bytes;
    std::cout<<"{\"pairs\":"<<count<<",\"warmup\":"<<warmup
             <<",\"staged_payload_bytes\":"<<payload*3<<",\"resident_payload_bytes\":"<<payload
             <<",\"checksum\":"<<checksum;
    // Same nearest-rank convention as the inference timing harness.
    for (unsigned route=0; route<2; ++route) {
        const auto label=route ? "resident" : "staged";
        for (unsigned q:{50u,95u,99u})
            std::cout<<",\""<<label<<"_p"<<q<<"_ns\":"<<ns[route][(count*q+99)/100-1];
        std::cout<<",\""<<label<<"_max_ns\":"<<ns[route].back();
    }
    std::cout<<",\"slot\":"<<slot.diagnostics()<<"}\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
