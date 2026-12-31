#include <axon/db/window.hpp>
#include <axon/db/trace.hpp>
#include <array>
#include <random>
#include <source_location>

using namespace axon::db;
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("snapshot test line "+std::to_string(loc.line()));
}
// Compare the incremental implementation with a complete independent
// materialization. Include sliding windows, gaps, late corrections and epochs.
void randomized(std::size_t rows, std::size_t columns) {
    std::mt19937 rng(1009 + rows + 23 * columns);
    SnapshotWindow window(rows, columns);
    std::vector<RowVersion> manifest(rows), previous;
    std::vector<float> output(rows * columns), expected(output.size());
    std::uint64_t epoch = 1;
    for (std::size_t step = 0; step < 160; ++step) {
        if (step % 23 == 0) { ++epoch; previous.clear(); }
        if (step % 37 == 0) { window.invalidate(); previous.clear(); }
        if (step % 4 != 1) {
            for (std::size_t i = 0; i < rows; ++i) {
                auto key = static_cast<std::int64_t>(step / 8 + 3 * i + (step % 7 ? 0 : rng() % 3));
                manifest[i] = {key, static_cast<std::int64_t>(rng() % 13 == 0)};
            }
        }
        std::size_t first = rows, last = 0;
        for (std::size_t i = 0; i < rows; ++i) {
            auto version = manifest[i];
            if (std::ranges::find(previous, version) == previous.end()) {
                first = std::min(first, i);
                last = i + 1;
            }
            for (std::size_t j = 0; j < columns; ++j)
                expected[i * columns + j] = float(epoch * 100000 + version.key * 100 +
                                                  version.revision * 50 + j);
        }
        unsigned calls = 0;
        std::ranges::fill(output, -1);
        const auto loaded = window.refresh(epoch, manifest, output, [&](auto begin, auto end, auto dest) {
            check(begin == first && end == last && dest.size() == (end - begin) * columns);
            ++calls;
            std::copy_n(expected.data() + begin * columns, dest.size(), dest.data());
        });
        check(calls == (last != 0) && loaded == (last ? last - first : 0) && output == expected);
        previous = manifest;
    }
}

int main() {
    for (auto rows : {1, 2, 17, 129})
        for (auto width : {1, 5, 32}) randomized(rows, width);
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
