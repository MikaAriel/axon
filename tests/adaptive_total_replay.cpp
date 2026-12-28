// Test-only transport for paired Python/C++ policy fixtures and archived
// startup estimates. Inputs never select hardware or execute a plan.
#include <axon/adaptive_select.hpp>
#include <iostream>
#include <string>

namespace {
using namespace axon::hetero;
bool identity(WorkloadKey& key, StartState& state) {
    std::string token, name;
    if (!(std::cin>>token>>name) || token.size()!=key.size()) return false;
    std::copy(token.begin(),token.end(),key.begin());
    if (name=="fresh") state=StartState::fresh;
    else if (name=="new_shape") state=StartState::new_shape;
    else if (name=="reuse") state=StartState::reuse;
    else return false;
    return true;
}

bool sample(TotalRun& r) {
    auto& c=r.candidate;
    auto& o=c.observed;
    auto& m=o.memory;
    auto& t=c.tail;
    std::string name;
    if (!identity(r.key,r.state) ||
        !(std::cin>>r.session>>r.direct>>r.total_ns>>r.first_ns>>r.warm_p50_ns
           >>name>>o.setup_ns>>o.p50_ns>>o.p99_ns>>c.n>>c.correct>>c.ordered>>c.available
           >>m.pinned>>m.device>>c.bar_bytes>>t.cpu_ns>>t.gpu_ns>>t.transfer_ns>>t.queue_ns
           >>t.overlap_ns>>t.sync_ns>>c.misses)) return false;
    // Matched fixture: 16x2x1 FP32, finite host allocation.
    c.shape={16,2,1,32};
    m.host=512;
    m.physical=m.host+m.device;
    if (name=="cpu" || name=="cpu1") {
        o.placement.cpu_rows=c.shape.rows;
        c.route=name=="cpu" ? Route::cpu : Route::cpu_bound;
    } else if (name=="pinned") c.route=Route::pinned;
    else if (name=="dma") c.route=Route::dma;
    else return false;
    return true;
}
} // namespace

int main() {
    using namespace axon::hetero;
    std::string command;
    std::size_t checked=0;
    while (std::cin>>command) {
        if (command=="estimate") {
            std::uint64_t a{}, b{}, c{}, d{};
            if (!(std::cin>>a>>b>>c>>d)) return 2;
            std::cout<<break_even_calls(a,b,c,d).value_or(0)<<'\n';
        } else if (command=="pair") {
            Tuning t{{4096,0,0,8192}};
            WorkloadKey key{};
            StartState state{};
            std::size_t n{}, m{};
            std::array<TotalPair,48> pairs{};
            if (!identity(key,state) ||
                !(std::cin>>n>>m>>t.calls>>t.limits.pinned_bytes>>t.limits.device_bytes
                         >>t.bar_bytes>>t.deadline_ns>>t.tune>>t.realtime) ||
                n>pairs.size() || m>pairs.size()-n) return 2;
            for (auto& pair:std::span(pairs).first(n+m))
                for (auto& run:pair) if (!sample(run)) return 2;
            const auto answer=assess_total(std::span(pairs).first(n),
                std::span(pairs).subspan(n,m),key,state,t);
            std::cout<<answer.accepted<<' '<<answer.reason<<' '
                     <<answer.break_even_calls.value_or(0)<<'\n';
            if (answer.accepted) {
                // A matching digest cannot excuse a layout change.
                ++pairs[n][0].candidate.shape.rows;
                if (assess_total(std::span(pairs).first(n),std::span(pairs).subspan(n,m),
                                 key,state,t).accepted) return 1;
            }
        } else return 2;
        ++checked;
    }
    return checked && std::cin.eof() ? 0 : 2;
}
