#include "paired.hpp"

#include <axon/memory/pool.hpp>

#include <algorithm>
#include <chrono>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace axon::benchmark {
namespace {
using Clock = std::chrono::steady_clock;

std::uint64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

}  // namespace

Samples measure_math(math::Kernel candidate, std::size_t columns) {
    if (!columns || columns > 4096 || !math::supported(candidate))
        throw std::invalid_argument("invalid calibration width or unsupported kernel");
    using Value = std::int64_t;
    const std::size_t count = 8 * columns;
    std::vector<Value> input(count), expected(count), output(count);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = (i * 7 + i / columns) % 11 < 4 ? -1 : static_cast<Value>(i + 1);
        const auto previous = i < columns ? 0 : expected[i - columns];
        expected[i] = input[i] > 0 ? input[i] : previous;
    }
    const axon_i64_view_v1 view{sizeof(view), 1, input.data(), count * sizeof(Value),
                                8, columns, columns * sizeof(Value), sizeof(Value)};
    const auto operations = std::min<std::size_t>(128, 32768 / count);
    return detail::compare(operations, [&](bool tuned, unsigned) {
        const auto kernel = tuned ? candidate : math::Kernel::baseline;
        std::ranges::fill(output, -1);
        const auto start = Clock::now();
        for (std::size_t i = 0; i < operations; ++i) {
            if (math::fill_forward(kernel, &view, nullptr, 0, output.data(), count) != AXON_OK)
                throw std::runtime_error("math calibration failed");
        }
        const auto ns = elapsed(start);
        if (output != expected) throw std::runtime_error("incorrect calibration output");
        return ns;
    });
}

Samples measure_frames(std::size_t bytes, std::size_t simultaneous, bool local) {
    if (!bytes || bytes > 65536 || !simultaneous || simultaneous > 64)
        throw std::invalid_argument("invalid calibration frame size or count");
    constexpr auto alignment = memory::block_alignment;
    const auto block = (bytes + alignment - 1) / alignment * alignment;
    if (block * simultaneous > (1u << 20))
        throw std::invalid_argument("calibration payload exceeds 1 MiB");
    const memory::SizeClass spec{block, simultaneous, simultaneous};
    auto pool = local ? memory::Pool::local({spec}) : memory::Pool{spec};
    std::vector<bulk::Frame> held;
    held.reserve(simultaneous);
    const auto bursts = std::max<std::size_t>(1, std::min(256 / simultaneous,
                                                         (128u << 10) / (bytes * simultaneous)));
    const auto written = (bytes + 1) / 2;
    std::size_t offset = 0;
    std::byte marker{};
    const bulk::Producer fill = [&](std::span<std::byte> out) {
        std::fill_n(out.data() + offset, written, marker);
    };
    return detail::compare(bursts * simultaneous, [&](bool tuned, unsigned pair) {
        const auto before = pool.stats();
        const auto start = Clock::now();
        for (std::size_t b = 0; b < bursts; ++b) {
            // Alternate halves so stale data is visible on reuse.
            offset = (pair + b) % 2 ? bytes - written : 0;
            for (std::size_t i = 0; i < simultaneous; ++i) {
                marker = std::byte(i + 1);
                if (tuned) {
                    auto frame = pool.try_frame(bytes, fill);
                    if (!frame) throw std::runtime_error("calibration pool exhausted");
                    held.push_back(std::move(*frame));
                } else {
                    // Mirror the non-shared Frame::produce path without a network dependency.
                    std::vector<std::byte> data(bytes);
                    fill(data);
                    held.emplace_back(std::move(data));
                }
            }
            for (std::size_t i = 0; i < simultaneous; ++i) {
                const auto data = held[i].bytes();
                if (data.size() != bytes || data[offset] != std::byte(i + 1) ||
                    (bytes > 1 && data[offset ? 0 : bytes - 1] != std::byte{}))
                    throw std::runtime_error("incorrect calibration frame");
            }
            held.clear();
        }
        const auto ns = elapsed(start);
        const auto after = pool.stats();
        if (after.hits - before.hits != (tuned ? bursts * simultaneous : 0) ||
            after.growths || after.misses || after.in_use_blocks || after.in_use_bytes ||
            after.reserved_bytes != block * simultaneous)
            throw std::runtime_error("incorrect calibration pool accounting");
        return ns;
    });
}
}  // namespace axon::benchmark
