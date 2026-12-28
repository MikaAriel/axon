#pragma once

#include "heterogeneous.hpp"
#include "abi/numeric.h"
#include <algorithm>
#include <array>
#include <climits>
#include <optional>

namespace axon::hetero {

// Timings in ns. Use one matched workload, device, output contract and
// thread configuration. Zero components mean no separate phase receipt.
enum class Route { cpu, cpu_bound, dma, pinned, mapped, gdr, split, reuse, lt };
struct Components {
    std::uint64_t cpu_ns{}, gpu_ns{}, transfer_ns{}, queue_ns{}, overlap_ns{}, sync_ns{};
};
struct Measured {
    Route route{};
    Product shape{};
    Observation observed{}; // actual placement, complete host-to-host latencies and storage
    std::uint64_t n{}, misses{};
    std::size_t bar_bytes{};
    Components tail{};
    // Caller attests output equivalence, safe aliasing/ownership and
    // device completion ordering, plus availability of the actual route.
    bool correct{}, ordered{}, available{};
};
struct Tuning {
    MemoryLimits limits{};
    std::size_t bar_bytes{};
    std::uint64_t calls{}, deadline_ns{}; // zero deadline means unconstrained
    bool tune{}, realtime{};
};

namespace ranking {
using Ns = std::uint64_t;
constexpr Ns max_ns=INT64_MAX;
struct Cost {
    Ns whole{}, remainder{};
    bool operator<(Cost b) const noexcept {
        return whole<b.whole || (whole==b.whole && remainder<b.remainder);
    }
};

// Compare cost*calls + setup exactly without multiplying or truncating.
// Operands are bounded by INT64_MAX and the denominator is common.
inline Cost cost(Ns value,Ns setup,Ns calls) noexcept {
    return {value+setup/calls,setup%calls};
}

inline bool route_valid(const Measured& c, const Tuning& t) noexcept {
    const auto& [p,p50,p99,setup,m]=c.observed;
    const auto& [rows,k,n,bits]=c.shape;
    const auto& cap=t.limits;
    if (c.route<Route::cpu || c.route>Route::lt || p.cpu_provider>AXON_NUMERIC_ONEMKL ||
        !c.correct || !c.ordered || !c.available || !c.n || c.n>max_ns || c.misses>c.n ||
        !p50 || p50>p99 || p99>max_ns || setup>max_ns ||
        !rows || !k || !n || std::max({rows,k,n})>INT_MAX || (bits!=32 && bits!=64) ||
        p.cpu_rows>rows || p.schedule<Schedule::overlap || p.schedule>Schedule::worker ||
        p.exchange<Exchange::dma || p.exchange>Exchange::gdr ||
        m.pinned>m.host || m.host>SIZE_MAX-m.device || m.physical!=m.host+m.device ||
        m.host>cap.cpu_bytes || m.device>cap.device_bytes || m.pinned>cap.pinned_bytes ||
        m.physical>cap.physical_bytes || c.bar_bytes>t.bar_bytes) return false;
    // Validate the minimum row-plan payload with checked arithmetic, including
    // both host bindings, the host snapshot and GPU-resident weight slice.
    const auto unit=bits/8;
    if (k>SIZE_MAX/unit/n || rows>SIZE_MAX/unit/k || rows>SIZE_MAX/unit/n) return false;
    const auto input=k*n*unit, weight=rows*k*unit, output=rows*n*unit;
    if (input>m.host || weight>m.host-input || output>m.host-input-weight) return false;
    const auto gpu_rows=rows-p.cpu_rows;
    if (!gpu_rows) return (c.route==Route::cpu || c.route==Route::cpu_bound) && !m.device && !c.bar_bytes &&
                           p.exchange==Exchange::dma && !p.lt;
    const auto gpu_weights=gpu_rows*k*unit;
    if (m.device<gpu_weights || m.pinned<input+output+gpu_weights) return false;
    if (p.exchange!=Exchange::mapped) {
        const auto staging=p.exchange==Exchange::gdr ? std::size_t(131071) : input;
        if (staging>m.device-gpu_weights || gpu_rows*n*unit>m.device-gpu_weights-staging) return false;
    }
    if (p.exchange==Exchange::gdr) {
        if (input>65536 || c.bar_bytes<65536) return false;
    } else if (c.bar_bytes) return false;
    if (p.cpu_rows) return c.route==Route::split;
    switch (c.route) {
    case Route::pinned:
    case Route::dma:
    case Route::reuse: return p.exchange==Exchange::dma && !p.lt;
    case Route::lt: return p.exchange==Exchange::dma && p.lt;
    case Route::mapped: return p.exchange==Exchange::mapped;
    case Route::gdr: return p.exchange==Exchange::gdr;
    default: return false;
    }
}

inline std::optional<Ns> score(const Measured& c, const Tuning& t) noexcept {
    if (!route_valid(c,t)) return {};
    const auto& a=c.tail;
    Ns total=0;
    for (auto v:{a.cpu_ns,a.gpu_ns,a.transfer_ns}) {
        if (v>max_ns-total) return {};
        total+=v;
    }
    if (a.overlap_ns>total-std::max({a.cpu_ns,a.gpu_ns,a.transfer_ns})) return {};
    total-=a.overlap_ns;
    for (auto v:{a.queue_ns,a.sync_ns}) {
        if (v>max_ns-total) return {};
        total+=v;
    }
    return std::max(total,c.observed.p99_ns);
}
} // namespace ranking

// Preparation-time proposal only. Index 0 is the explicit baseline. No
// admissible baseline returns nullopt, never an implicit GPU fallback.
// This overload does not publish a profile or launch any work.
[[nodiscard]] inline std::optional<std::size_t>
select(std::span<const Measured> samples, const Tuning& t) noexcept {
    using namespace ranking;
    if (samples.empty()) return {};
    const auto& base=samples.front();
    const auto baseline=score(base,t);
    if (!baseline) return {};
    const auto& cap=t.limits;
    if (!t.tune || t.realtime || !t.calls || t.calls>max_ns || t.deadline_ns>max_ns ||
        samples.size()>17 || std::max({cap.cpu_bytes,cap.device_bytes,cap.pinned_bytes,
                                        cap.physical_bytes,t.bar_bytes})==SIZE_MAX) return 0;
    const auto& ref=base.observed;
    const auto median=cost(ref.p50_ns,ref.setup_ns,t.calls);
    const auto measured=cost(ref.p99_ns,ref.setup_ns,t.calls);
    auto best=cost(*baseline,ref.setup_ns,t.calls);
    std::size_t selected=0;
    std::array<bool,static_cast<unsigned>(Route::lt)+1> seen{};
    seen[static_cast<unsigned>(base.route)]=true;
    for (std::size_t i=1;i<samples.size();++i) {
        const auto& c=samples[i];
        const auto tail=score(c,t);
        if (!tail) continue;
        const auto route=static_cast<unsigned>(c.route);
        if (seen[route]) return 0;
        seen[route]=true;
        const auto& s=c.shape;
        const auto& o=c.observed;
        if (s.rows!=base.shape.rows || s.inner!=base.shape.inner || s.columns!=base.shape.columns ||
            s.bits!=base.shape.bits || c.n!=base.n || c.misses>base.misses ||
            o.p50_ns>ref.p50_ns || o.p99_ns>ref.p99_ns || median<cost(o.p50_ns,o.setup_ns,t.calls) ||
            !(cost(o.p99_ns,o.setup_ns,t.calls)<measured) ||
            (t.deadline_ns && (*tail>t.deadline_ns || c.misses))) continue;
        const auto proposed=cost(*tail,o.setup_ns,t.calls);
        if (proposed<best) { best=proposed; selected=i; }
    }
    return selected;
}

} // namespace axon::hetero
