#pragma once

#include <axon/adaptive_activity.hpp>
#include <axon/inference.hpp>
#include <algorithm>
#include <cstring>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace inference_activity {
using namespace axon::adaptive::activity;
constexpr std::uint64_t operation=1;

struct Total {
    std::uint64_t count{}, ns{}, bytes{};
    void add(const Record& event) {
        const auto duration=event.end_ns-event.begin_ns;
        if (!event.begin_ns || event.end_ns<=event.begin_ns ||
            duration>UINT64_MAX-ns || event.bytes>UINT64_MAX-bytes)
            throw std::runtime_error("invalid CUPTI activity extent");
        ++count;
        ns+=duration;
        bytes+=event.bytes;
    }
};

// Account for each GPU record once even when the runtime and driver API
// both link to it. D2D traffic does not belong in the host transfer totals.
inline std::string summarize(const Report& report, std::span<const Record> events,
                             std::size_t input_bytes, std::size_t output_bytes) {
    if (!report.complete() || report.captured!=events.size() || events.size()>capacity ||
        !report.sdk_version || report.loaded_version!=report.sdk_version)
        throw std::runtime_error("incomplete CUPTI capture or incompatible CUPTI API");
    std::vector<Record> tagged;
    for (const auto& api : events) {
        if (api.kind!=Kind::driver && api.kind!=Kind::runtime) continue;
        if (std::ranges::any_of(events,[&](const Record& tag) {
                return tag.kind==Kind::external && tag.operation==operation && linked(api,tag);
            })) tagged.push_back(api);
    }
    Total kernel,up,down,local;
    std::vector<Record> kernels;
    std::uint64_t begin=UINT64_MAX,end=0;
    std::uint32_t device{};
    for (const auto& e : events) {
        if (e.kind!=Kind::kernel && e.kind!=Kind::copy) continue;
        if (!std::ranges::any_of(tagged,[&](const Record& api){return linked(api,e);}))
            throw std::runtime_error("unattributed CUPTI kernel or copy");
        if (begin!=UINT64_MAX && device!=e.device) throw std::runtime_error("mixed CUPTI devices");
        device=e.device;
        begin=std::min(begin,e.begin_ns);
        end=std::max(end,e.end_ns);
        if (e.kind==Kind::kernel) { kernel.add(e); kernels.push_back(e); }
        else if (!e.bytes) throw std::runtime_error("empty CUPTI copy");
        else if (e.direction==1) up.add(e);     // CUPTI_ACTIVITY_MEMCPY_KIND_HTOD
        else if (e.direction==2) down.add(e);   // CUPTI_ACTIVITY_MEMCPY_KIND_DTOH
        else if (e.direction==8) local.add(e);  // CUPTI_ACTIVITY_MEMCPY_KIND_DTOD
        else throw std::runtime_error("unexpected CUPTI transfer direction");
    }
    // The resident attention backend downloads a partial summary that
    // also carries a maximum and denominator per output row.
    if (!kernel.count || !up.count || !down.count || up.bytes!=input_bytes || down.bytes<output_bytes)
        throw std::runtime_error("missing CUPTI kernel or inconsistent host transfers");
    std::ranges::stable_sort(kernels,{},&Record::begin_ns);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << R"({"source":"cupti","calls":1,"api_version":)" << report.loaded_version
        << R"(,"captured":)" << events.size() << R"(,"vendor_dropped":)" << report.vendor_dropped
        << R"(,"gpu_span_ns":)" << end-begin
        << R"(,"kernel_count":)" << kernel.count << R"(,"kernel_ns":)" << kernel.ns
        << R"(,"kernel_intervals_ns":[)";
    // GPU offsets only. A library operation can launch multiple kernels.
    for (std::size_t i=0;i<kernels.size();++i) {
        const auto& k=kernels[i];
        if (i) out << ',';
        out << '[' << k.begin_ns-begin << ',' << k.end_ns-k.begin_ns << ']';
    }
    out << ']' << R"(,"h2d_bytes":)" << up.bytes << R"(,"h2d_ns":)" << up.ns
        << R"(,"d2h_bytes":)" << down.bytes << R"(,"d2h_ns":)" << down.ns
        << R"(,"d2d_bytes":)" << local.bytes << R"(,"d2d_ns":)" << local.ns << '}';
    return out.str();
}
} // namespace inference_activity

// One explicit capture in an isolated CLI process after the latency trials.
// The caller supplies the last uninstrumented output for an exact comparison.
inline std::string profile_activity(axon::inference::Engine& engine, std::span<const float> x,
                                    std::span<float> y) {
    using namespace inference_activity;
    if (!compiled()) throw std::runtime_error("CUPTI activity support not built");
    const std::vector<float> expected(y.begin(),y.end());
    const auto status=start(true);
    if (status!=Status::active)
        throw std::runtime_error("cannot start CUPTI capture, status " + std::to_string(int(status)));
    if (!push(operation)) {
        (void)stop();
        throw std::runtime_error("cannot tag CUPTI inference");
    }
    try {
        engine.run(x,y);
    } catch (...) {
        (void)pop(operation);
        (void)stop();
        throw;
    }
    const bool paired=pop(operation);
    const auto report=stop();
    if (!paired || std::memcmp(expected.data(),y.data(),y.size_bytes()))
        throw std::runtime_error("CUPTI tag or diagnostic result mismatch");
    return summarize(report,records(),x.size_bytes(),y.size_bytes());
}
