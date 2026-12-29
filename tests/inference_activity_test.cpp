// Synthetic CUPTI records only. This test never loads the driver or a profiler.
#include "../tools/inference_activity.hpp"

#include <iostream>
#include <source_location>

int main() try {
    using namespace inference_activity;
    const std::vector<Record> events{
        {.kind=Kind::driver,.correlation=3},
        {.kind=Kind::runtime,.correlation=4},
        {.kind=Kind::external,.correlation=3,.operation=operation},
        {.kind=Kind::external,.correlation=4,.operation=operation},
        // Linked to both API records. This is still one transfer.
        {.kind=Kind::copy,.correlation=3,.runtime_correlation=4,.direction=1,.begin_ns=10,.end_ns=30,.bytes=32},
        {.kind=Kind::copy,.runtime_correlation=4,.direction=2,.begin_ns=51,.end_ns=63,.bytes=64},
        {.kind=Kind::kernel,.correlation=3,.begin_ns=30,.end_ns=50},
        {.kind=Kind::copy,.correlation=3,.direction=8,.begin_ns=41,.end_ns=54,.bytes=16},
    };
    const Report report{.status=Status::finished,.sdk_version=123,.loaded_version=123,.captured=events.size()};
    const auto json=summarize(report,events,32,64);
    for (auto field : {"\"kernel_count\":1,", "\"kernel_ns\":20,", "\"gpu_span_ns\":53,",
                       "\"h2d_bytes\":32,", "\"h2d_ns\":20,", "\"d2h_bytes\":64,",
                       "\"d2h_ns\":12,", "\"d2d_bytes\":16,", "\"d2d_ns\":13}"})
        if (!json.contains(field)) throw std::runtime_error("unexpected CUPTI summary");

    auto extra=events;
    extra.push_back({.kind=Kind::kernel,.correlation=3,.begin_ns=14,.end_ns=24});
    auto complete=report;
    ++complete.captured;
    if (!summarize(complete,extra,32,64).contains(R"("kernel_intervals_ns":[[4,10],[20,20]])"))
        throw std::runtime_error("expected ordered GPU-relative kernel intervals");

    auto reject=[&](auto change, std::source_location where=std::source_location::current()) {
        auto r=report;
        auto e=events;
        change(r,e);
        try {
            (void)summarize(r,e,32,64);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error("accepted invalid activity at line "+std::to_string(where.line()));
    };
    reject([](auto& r,auto&){ ++r.vendor_dropped; });
    reject([](auto& r,auto&){ ++r.invalid; });
    reject([](auto& r,auto&){ ++r.overflow; });
    reject([](auto& r,auto&){ ++r.errors; });
    reject([](auto& r,auto&){ ++r.refused_buffers; });
    reject([](auto& r,auto&){ ++r.loaded_version; });
    reject([](auto& r,auto&){ ++r.captured; });
    reject([](auto&,auto& e){ ++e[2].operation; });
    reject([](auto&,auto& e){ ++e[4].bytes; });
    reject([](auto&,auto& e){ --e[5].bytes; });
    reject([](auto&,auto& e){ ++e[7].direction; });
    reject([](auto&,auto& e){ ++e[7].device; });
    reject([](auto&,auto& e){ e[7].end_ns=41; });
    reject([](auto&,auto& e){ e[6].kind=Kind::runtime; });
    reject([](auto& r,auto& e){ r.captured=capacity+1; e.resize(r.captured); });
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
