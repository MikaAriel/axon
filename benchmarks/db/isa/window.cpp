#include <axon/db/window.hpp>
// Compile the two headers in one process, changing only the class names.
#define RowVersion PreviousRow
#define SnapshotWindow PreviousWindow
#include "before_window.hpp"
#undef SnapshotWindow
#undef RowVersion

#include <chrono>
#include <iostream>
#include <string_view>
#include <vector>

using namespace axon::db;
using Clock = std::chrono::steady_clock;
using ns = std::chrono::nanoseconds;

template<class Window, class Version>
struct Fixture {
    std::size_t rows, cols;
    Window window{rows, cols};
    std::vector<Version> manifest = std::vector<Version>(rows);
    std::vector<float> source = std::vector<float>(rows * cols);
    std::vector<float> output = std::vector<float>(rows * cols);
    std::uint64_t epoch = 1;

    long long step(std::string_view trace, unsigned index) {
        if (trace == "epoch") ++epoch;
        for (std::size_t i = 0; i < rows; ++i) {
            auto& v = manifest[i];
            v.key = static_cast<std::int64_t>(i + (trace == "slide" ? index : 0));
            if ((trace == "one" && i == rows / 2) || (trace == "scattered" && i % 17 == 0))
                ++v.revision;
            for (std::size_t j = 0; j < cols; ++j)
                source[i * cols + j] = float(v.key * 64 + j + epoch * 7 + v.revision * 13);
        }
        std::ranges::fill(output, -1.f);
        const auto start = Clock::now();
        auto count = window.refresh(epoch, manifest, output, [&](std::size_t begin, std::size_t end,
                                                                  std::span<float> dst) {
            std::copy_n(source.data() + begin * cols, (end - begin) * cols, dst.data());
        });
        const auto took = std::chrono::duration_cast<ns>(Clock::now() - start).count();
        const auto wanted = (index == 0 || trace == "epoch") ? rows :
            trace == "hit" ? 0 : trace == "scattered" ? 1 + ((rows - 1) / 17) * 17 : 1;
        if (output != source || count != wanted) throw std::runtime_error("snapshot or extent mismatch");
        return took;
    }
};

int main() {
    std::cout << "rows,columns,trace,pair,order,old_ns,new_ns\n";
    for (auto [rows, cols] : {std::pair{64u, 8u}, {1024u, 4u}, {1024u, 32u}, {4096u, 4u}}) {
        for (auto trace : {"hit", "slide", "one", "scattered", "epoch"}) {
            Fixture<PreviousWindow, PreviousRow> before{rows, cols};
            Fixture<SnapshotWindow, RowVersion> after{rows, cols};
            for (unsigned i = 0; i < 544; ++i) {
                long long a, b;
                if (i % 2 == 0) {
                    a = before.step(trace, i);
                    b = after.step(trace, i);
                } else {
                    b = after.step(trace, i);
                    a = before.step(trace, i);
                }
                if (i >= 32)
                    std::cout << rows << ',' << cols << ',' << trace << ',' << i - 32 << ','
                              << (i % 2 ? "BA" : "AB") << ',' << a << ',' << b << '\n';
            }
        }
    }
}
