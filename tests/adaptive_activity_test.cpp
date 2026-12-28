#include <axon/adaptive_activity.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <string_view>
#ifdef AXON_ACTIVITY_GPU_TEST
#include <axon/heterogeneous.hpp>
#include <axon/workload_trace.hpp>
#endif

namespace {
using namespace axon::adaptive::activity;

constexpr bool joins() {
    Record runtime{.kind=Kind::runtime,.correlation=7};
    Record driver{.kind=Kind::driver,.correlation=11};
    Record move{.kind=Kind::copy,.correlation=11,.runtime_correlation=7};
    Record kernel{.kind=Kind::kernel,.correlation=11};
    Record op{.kind=Kind::external,.correlation=11,.operation=5};
    Record orphan{.kind=Kind::driver};
    return linked(runtime,move) && linked(driver,move) && linked(driver,kernel) &&
           !linked(runtime,kernel) && linked(driver,op) && !linked(runtime,op) &&
           !linked(orphan,Record{.kind=Kind::copy}) && !linked(move,kernel);
}
static_assert(joins());

int passive() {
    if (start(false)!=Status::denied || !records().empty() || push(1) || pop(1) ||
        stop().status!=Status::inactive || stop().complete()) return 1;
    if (!compiled() && start(true)!=Status::unavailable) return 1;
    Report r{.status=Status::finished,.captured=1};
    if (!r.complete()) return 1;
    ++r.vendor_dropped;
    if (r.complete()) return 1;
    std::cout<<"activity_passive=passed compiled="<<compiled()<<'\n';
    return 0;
}

#ifdef AXON_ACTIVITY_GPU_TEST
int diagnostic() {
    using namespace axon::hetero;
    if (!compiled()) return 77;
    constexpr std::size_t m=64,k=32,n=8;
    std::array<float,m*k> w{};
    std::array<float,k*n> x{};
    std::array<float,m*n> y{};
    w.fill(1);
    x.fill(2);
    RowEngine engine({.device=0});
    RowPlan plan(engine,{m,k,n,32},{0,Exchange::dma},std::as_bytes(std::span(w)));
    (void)plan.execute<float>(x,y);
    axon::workload::Event host{};
    axon::workload::Recorder recorder({.capacity=4,.async=false},
        [](const axon::workload::Event& e,void* ptr) noexcept {
            *static_cast<axon::workload::Event*>(ptr)=e;
        },&host);
    const auto status=start(true);
    if (status!=Status::active) {
        const auto r=stop();
        std::cout<<"{\"status\":\"unavailable\",\"code\":"<<int(status)
                 <<",\"sdk\":"<<r.sdk_version<<",\"runtime\":"<<r.loaded_version<<"}\n";
        return 77;
    }
    x.fill(-3);
    Run run;
    bool exited{};
    {
        axon::workload::Scope scope(recorder);
        scope.context({.op=1,.input={1,1,1},.output={2,1,1},.correlation=1});
        const bool entered=push(1);
        run=plan.execute<float>(x,y);
        exited=entered && pop(1);
    }
    const auto report=stop();
    const auto& app=recorder.finish();
    const auto events=records();
    const bool correct=std::ranges::all_of(y,[](float f){return f==-96;});
    std::uint64_t origin=UINT64_MAX;
    unsigned kernels=0, external=0, api_calls=0;
    std::uint64_t up=0,down=0;
    for (const auto& e:events) {
        if (e.kind!=Kind::external) origin=std::min(origin,e.begin_ns);
        if (e.kind==Kind::runtime || e.kind==Kind::driver) { ++api_calls; continue; }
        if (!std::ranges::any_of(events,[&](const Record& api){return linked(api,e);})) continue;
        if (e.kind==Kind::external && e.operation==1) ++external;
        if (e.kind==Kind::kernel) ++kernels;
        if (e.kind==Kind::copy && e.direction==1) up+=e.bytes;   // CUPTI_ACTIVITY_MEMCPY_KIND_HTOD
        if (e.kind==Kind::copy && e.direction==2) down+=e.bytes; // CUPTI_ACTIVITY_MEMCPY_KIND_DTOH
    }
    const bool ok=report.complete() && correct && exited && kernels && external &&
                  app.recorded==1 && !app.dropped && !app.failed && host.correlation==1 &&
                  host.end_ns>host.begin_ns && host.h2d==run.h2d && host.d2h==run.d2h &&
                  up==run.h2d && down==run.d2h && up==sizeof(x) && down==sizeof(y);
    std::cout<<"{\"status\":\""<<(ok?"verified":"incomplete")<<"\",\"clock\":\"cupti_relative_ns\""
             <<",\"sdk\":"<<report.sdk_version<<",\"runtime\":"<<report.loaded_version
             <<",\"correct\":"<<correct<<",\"cpu_api_calls\":"<<api_calls
             <<",\"linked_kernels\":"<<kernels<<",\"linked_external\":"<<external
             <<",\"linked_h2d\":"<<up<<",\"linked_d2h\":"<<down
             <<",\"plan_h2d\":"<<run.h2d<<",\"plan_d2h\":"<<run.d2h
             <<",\"host_correlation\":"<<host.correlation<<",\"host_dropped\":"<<app.dropped
             <<",\"host_duration_ns\":"<<(host.end_ns-host.begin_ns)
             <<",\"captured\":"<<report.captured<<",\"overflow\":"<<report.overflow
             <<",\"vendor_dropped\":"<<report.vendor_dropped<<",\"refused_buffers\":"<<report.refused_buffers
             <<",\"invalid\":"<<report.invalid<<",\"errors\":"<<report.errors<<",\"records\":[";
    bool first=true;
    for (const auto& e:events) {
        if (!first) std::cout<<',';
        first=false;
        std::cout<<'['<<int(e.kind)<<','<<e.correlation<<','<<e.runtime_correlation<<','<<e.callback
                 <<','<<e.direction<<','<<e.device<<','<<e.stream<<','
                 <<(e.begin_ns?e.begin_ns-origin:0)<<','<<(e.end_ns?e.end_ns-origin:0)<<','
                 <<e.bytes<<','<<e.operation<<']';
    }
    std::cout<<"]}\n";
    return ok?0:1;
}
#endif
} // namespace

int main(int argc,char** argv) try {
    if (argc==1) return passive();
    if (argc!=2 || std::string_view(argv[1])!="--exclusive-gpu") return 2;
#ifdef AXON_ACTIVITY_GPU_TEST
    return diagnostic();
#else
    std::cout<<"{\"status\":\"disabled\"}\n";
    return 77;
#endif
} catch (...) {
    (void)axon::adaptive::activity::stop();
    std::cerr<<"isolated activity test failed\n";
    return 1;
}
