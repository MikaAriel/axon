// Replay matched application receipts through the production C++ overload.
// The Python evidence verifier checks shape, transfers, order and run IDs first.
#include <axon/adaptive_select.hpp>
#include <iostream>
#include <string>

int main() {
    using namespace axon::hetero;
    std::size_t n{};
    std::array<Measured,17> samples{};
    unsigned checked=0;
    while (std::cin >> n) {
        if (n<1 || n>samples.size()) return 2;
        Tuning limits{{256u<<20,256u<<20,128u<<20,512u<<20},0,512,1000000,true,false};
        std::size_t expected{};
        if (!(std::cin >> expected >> limits.bar_bytes)) return 2;
        for (auto& c:std::span(samples).first(n)) {
            c={};
            auto& s=c.shape;
            auto& o=c.observed;
            auto& m=o.memory;
            std::string name;
            if (!(std::cin >> name >> s.rows >> s.inner >> s.columns >> o.setup_ns >> o.p50_ns >> o.p99_ns
                           >> c.n >> c.misses >> m.host >> m.device >> m.pinned >> c.bar_bytes)) return 2;
            s.bits=32;
            m.physical=m.host+m.device;
            if (name=="cpu" || name=="cpu1") {
                o.placement.cpu_rows=s.rows;
                c.route=name=="cpu"?Route::cpu:Route::cpu_bound;
            } else if (name=="split") {
                o.placement.cpu_rows=s.rows/16;
                c.route=Route::split;
            } else if (name=="gdr") {
                o.placement.exchange=Exchange::gdr;
                c.route=Route::gdr;
            } else if (name=="mapped") {
                o.placement.exchange=Exchange::mapped;
                c.route=Route::mapped;
            } else if (name=="pinned") c.route=Route::pinned;
            else if (name=="dma") c.route=Route::dma;
            else return 2;
            c.correct=c.ordered=c.available=true;
            if (!ranking::score(c,limits)) return 3;
        }
        if (select(std::span(samples).first(n),limits)!=expected) return 1;
        ++checked;
    }
    if (!std::cin.eof() || checked!=24) return 2;
    std::cout<<checked<<" C++ decisions matched\n";
}
