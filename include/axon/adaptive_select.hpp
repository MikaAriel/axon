#pragma once

#include "heterogeneous.hpp"
#include "abi/numeric.h"
#include <algorithm>
#include <array>
#include <climits>
#include <optional>
#include <string_view>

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

// One matched independent process per session. N includes the first result.
// observed.setup_ns ends before call 1. total_ns is one direct wall interval
// through consumption of result N. The warm median excludes call 1.
enum class StartState { fresh, new_shape, reuse };
using WorkloadKey = std::array<char,64>; // lowercase hex, exact layout / environment / budget digest
struct TotalRun {
    Measured candidate{};
    std::uint64_t total_ns{}, first_ns{};
    WorkloadKey key{};
    std::uint64_t session{};
    StartState state{};
    bool direct{};
    std::uint64_t warm_p50_ns{};
};
using TotalPair = std::array<TotalRun,2>; // baseline, proposed alternative
struct TotalDecision {
    bool accepted{};
    std::string_view reason{};
    std::optional<std::uint64_t> break_even_calls{};
};

// Diagnostic only. Both start costs include the first completed call.
// Return the earliest strictly cheaper integer N, or no estimate.
[[nodiscard]] inline std::optional<std::uint64_t>
break_even_calls(std::uint64_t base_start, std::uint64_t alt_start,
                 std::uint64_t base_warm, std::uint64_t alt_warm) noexcept {
    for (auto ns:{base_start,alt_start,base_warm,alt_warm})
        if (!ns || ns>ranking::max_ns) return {};
    if (base_warm<=alt_warm) return {};
    if (alt_start<base_start) return 1;
    const auto repeats=(alt_start-base_start)/(base_warm-alt_warm);
    if (repeats>ranking::max_ns-2) return {};
    return repeats+2;
}

namespace ranking {
// Compare fractions by Euclidean division, avoiding cross-products of ns.
struct Ratio {
    Ns num, den;
    bool operator<(Ratio rhs) const noexcept {
        auto [a,b]=*this;
        auto [c,d]=rhs;
        while (true) {
            if (a/b!=c/d) return a/b<c/d;
            a%=b;
            c%=d;
            if (!a || !c) return !a && c;
            // a/b < c/d iff d/c < b/a for nonzero remainders
            std::swap(a,d);
            std::swap(b,c);
        }
    }
};

// Median of paired held-out totals must be <= 9/10. Given both ratios
// below one, this means the two middle *savings* sum to >= 1/5. If
// neither exceeds 1/5 it is safe to multiply each numerator by five.
inline bool enough_gain(std::span<const TotalPair> holdout) noexcept {
    std::array<Ratio,32> ratios{};
    for (std::size_t i=0; i<holdout.size(); ++i)
        ratios[i]={holdout[i][1].total_ns,holdout[i][0].total_ns};
    std::sort(ratios.begin(),ratios.begin()+holdout.size());
    const auto x=ratios[(holdout.size()-1)/2], y=ratios[holdout.size()/2];
    const Ns u=x.den-x.num, v=y.den-y.num;
    if (u>x.den/5 || v>y.den/5) return true;
    return !(Ratio{u*5,x.den}<Ratio{y.den-v*5,y.den});
}

inline bool timing_ok(const TotalRun& r, Ns calls) noexcept {
    const auto& o=r.candidate.observed;
    if (r.candidate.n!=calls || !r.first_ns || r.total_ns>max_ns || r.total_ns<o.setup_ns)
        return false;
    const auto elapsed=r.total_ns-o.setup_ns;
    if (elapsed<std::max(r.first_ns,o.p99_ns)) return false;
    if (calls==1) return !r.warm_p50_ns && r.first_ns==o.p50_ns && o.p50_ns==o.p99_ns;
    return elapsed-r.first_ns>=std::max(calls-1,r.warm_p50_ns);
}

inline bool same_plan(const Measured& a, const Measured& b) noexcept {
    const auto& x=a.shape;
    const auto& y=b.shape;
    const auto& p=a.observed.placement;
    const auto& q=b.observed.placement;
    return a.route==b.route && x.rows==y.rows && x.inner==y.inner && x.columns==y.columns &&
        x.bits==y.bits && p.cpu_rows==q.cpu_rows && p.exchange==q.exchange &&
        p.schedule==q.schedule && p.lt==q.lt && p.cpu_provider==q.cpu_provider;
}
} // namespace ranking

// Additional conservative gate after the existing score. Train and holdout
// are disjoint, with at most 48 pairs. No allocation, dispatch or persistence.
[[nodiscard]] inline TotalDecision
assess_total(std::span<const TotalPair> train, std::span<const TotalPair> holdout,
             const WorkloadKey& key, StartState state, const Tuning& t) noexcept {
    using namespace ranking;
    if (!t.tune || t.realtime) return {false,"disabled"};
    const auto& cap=t.limits;
    if (state<StartState::fresh || state>StartState::reuse ||
        !std::all_of(key.begin(),key.end(),[](char c){
            return (c>='0' && c<='9') || (c>='a' && c<='f');
        }) || !t.calls || t.calls>max_ns || t.deadline_ns>max_ns ||
        std::max({cap.cpu_bytes,cap.device_bytes,cap.pinned_bytes,cap.physical_bytes,t.bar_bytes})==SIZE_MAX ||
        cap.pinned_bytes>max_ns || cap.device_bytes>max_ns || t.bar_bytes>max_ns)
        return {false,"invalid_request"};
    if (train.empty() || train.size()>16 || holdout.size()<6 || holdout.size()>32)
        return {false,"insufficient_sessions"};
    if (t.calls<(99/holdout.size())+1) return {false,"insufficient_tail"};
    std::array<Ns,48> seen{};
    std::optional<Ns> crossing=0;
    for (std::size_t i=0; i<train.size()+holdout.size(); ++i) {
        const auto& pair=i<train.size() ? train[i] : holdout[i-train.size()];
        const auto& [a,b]=pair;
        if (a.key!=key || b.key!=key || a.state!=state || b.state!=state) return {false,"identity"};
        if (!a.session || a.session>max_ns || a.session!=b.session ||
            std::find(seen.begin(),seen.begin()+i,a.session)!=seen.begin()+i) return {false,"session"};
        seen[i]=a.session;
        if (!a.direct || !b.direct) return {false,"indirect"};
        const auto tail=score(b.candidate,t);
        if (!tail || !score(a.candidate,t)) return {false,"ineligible"};
        if (!timing_ok(a,t.calls) || !timing_ok(b,t.calls)) return {false,"invalid_timing"};
        if (a.candidate.route==b.candidate.route) return {false,"same_route"};
        if (!same_plan(a.candidate,train.front()[0].candidate) ||
            !same_plan(b.candidate,train.front()[1].candidate)) return {false,"route_drift"};
        const auto& base=a.candidate.observed;
        const auto& alt=b.candidate.observed;
        if (i<train.size() && crossing) {
            const auto n=break_even_calls(base.setup_ns+a.first_ns,alt.setup_ns+b.first_ns,
                                          a.warm_p50_ns,b.warm_p50_ns);
            if (n) crossing=std::max(*crossing,*n);
            else crossing.reset();
        }
        if (t.deadline_ns && (b.candidate.misses || std::max(*tail,b.first_ns)>t.deadline_ns))
            return {false,"deadline",crossing};
        if (b.total_ns>=a.total_ns) return {false,"total",crossing};
        if (alt.p99_ns>base.p99_ns) return {false,"p99",crossing};
        const std::array<Measured,2> samples{a.candidate,b.candidate};
        if (select(samples,t)!=1) return {false,"proposal",crossing};
    }
    if (!enough_gain(holdout)) return {false,"insufficient_gain",crossing};
    return {true,"qualified",crossing};
}

} // namespace axon::hetero
