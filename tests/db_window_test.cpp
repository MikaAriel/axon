#include <axon/db/window.hpp>
#include <axon/db/trace.hpp>
#include <array>
#include <source_location>

using namespace axon::db;
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("snapshot test line "+std::to_string(loc.line()));
}
int main() {
    SnapshotWindow window(3, 2);
    std::array<RowVersion,3> versions{{{1,1}, {2,1}, {3,1}}};
    std::array<float,6> output{};
    auto fetch = [&](std::size_t begin, std::size_t end, std::span<float> data) {
        check(end>begin && data.size()==(end-begin)*2);
        for (auto i=begin;i<end;++i) {
            data[(i-begin)*2]=versions[i].key;
            data[(i-begin)*2+1]=versions[i].revision;
        }
    };
    check(window.refresh(1,versions,output,fetch)==3);
    output.fill(0);
    check(window.refresh(1,versions,output,fetch)==0 && output[4]==3);
    versions = {{{2,1},{3,1},{4,1}}};
    check(window.refresh(1,versions,output,fetch)==1 && output[0]==2 && output[4]==4);
    versions[1].revision++;
    check(window.refresh(1,versions,output,fetch)==1 && output[3]==2);
    versions[0].revision++;
    versions[2].revision++;
    try {
        window.refresh(1,versions,output,[](auto,auto,auto data) { data[0]=99; });
        check(false);
    } catch (const Error&) {}
    check(window.refresh(1,versions,output,fetch)==3 && output[0]==2 && output[5]==2);
    check(window.refresh(2,versions,output,fetch)==3);
    window.invalidate();
    check(window.refresh(2,versions,output,fetch)==3);
    versions[0]=versions[1];
    try { window.refresh(2,versions,output,fetch); check(false); } catch (const std::invalid_argument&) {}
    trace::Sample a,b;
    {
        trace::Scope scope(a,trace::Clock::now());
        { trace::Timer t(trace::Stage::query); }
        {
            trace::Scope nested(b);
            check(trace::poll_timeout_ms()==0);
            trace::Timer t(trace::Stage::prepare);
        }
        trace::Timer t(trace::Stage::connect);
    }
    check(trace::poll_timeout_ms()==-1 && a[trace::Stage::query].calls==1 &&
          !b[trace::Stage::query].calls && b[trace::Stage::prepare].calls==1 &&
          a[trace::Stage::connect].calls==1);
}
