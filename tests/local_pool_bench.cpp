// Synthetic bursts. Includes handoff and waiting in the remote case.
// Invoke under taskset with two allowed CPUs to pin the producer and reader.
// --frame-batches compares individual destruction (0) with release_frames.
#include <axon/memory.hpp>
#include <axon/task/thread.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {
using axon::bulk::Frame;
using axon::memory::Pool;
constexpr unsigned batch = 32, rounds = 256;
constexpr std::size_t bytes = 1024;

struct Burst {
    std::array<Frame, batch> frames;
    std::barrier<> phase{2};
    const Pool* owner{};
    unsigned group{};
    axon::memory::FrameReturnStats sent{};

    void release() {
        for (const auto& frame : frames)
            if (frame.bytes().size() != bytes || frame.bytes().front() != std::byte{7} ||
                frame.bytes().back() != std::byte{})
                throw std::runtime_error("incorrect frame contents");
        if (!group) {
            for (auto& frame : frames) frame = {};
            return;
        }
        const auto s = owner->release_frames(frames, group).value();
        sent.final_releases += s.final_releases;
        sent.publishes += s.publishes;
        sent.cas_retries += s.cas_retries;
        sent.peak_batch_bytes = std::max(sent.peak_batch_bytes, s.peak_batch_bytes);
    }
    void remote() {
        for (;;) {
            phase.arrive_and_wait();
            if (frames.front().bytes().empty()) break;
            release();
            phase.arrive_and_wait();
        }
    }
    void run(bool local, bool remote, unsigned sample, std::optional<unsigned> size = {}) {
        Pool pool = local ? Pool::local({{bytes, batch, batch}}) : Pool{{bytes, batch, batch}};
        owner = &pool;
        group = size.value_or(0);
        sent = {};
        const axon::bulk::Producer fill = [](auto data) { data.front() = std::byte{7}; };
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        for (unsigned i = 0; i < rounds; ++i) {
            for (auto& frame : frames) frame = pool.try_frame(bytes, fill).value();
            if (remote) {
                phase.arrive_and_wait();
                phase.arrive_and_wait();
            } else {
                release();
            }
        }
        const auto s = pool.stats();  // Include collection of the last batch.
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
        if (s.hits != batch * rounds || s.in_use_blocks || s.misses || s.growths ||
            s.remote_returns != (local && remote ? batch * rounds : 0) ||
            s.return_batches != (local && remote ? rounds : 0))
            throw std::runtime_error("incorrect batch accounting");
        owner = nullptr;
        if (group && (sent.final_releases != batch * rounds ||
                      sent.publishes != batch * rounds / group ||
                      sent.peak_batch_bytes != group * bytes))
            throw std::runtime_error("incorrect return publication count");
        if (!sample) return;
        std::cout << sample << ',' << remote << ',' << local << ',' << batch * rounds << ','
                  << ns.count() << ',' << s.remote_returns << ',' << s.return_batches;
        if (size) {
            std::cout << ',' << group << ',';
            if (group)
                std::cout << sent.publishes << ',' << sent.cas_retries << ',' << sent.peak_batch_bytes;
            else
                std::cout << s.remote_returns << ",," << bytes; // Direct CAS retries uninstrumented.
        }
        std::cout << '\n';
    }
};
}  // namespace

int main(int argc, char** argv) {
    const bool batches = argc == 2 && std::string_view(argv[1]) == "--frame-batches";
    if (argc != 1 && !batches) return 2;
    Burst burst;
    const auto cpus = axon::task::allowed_cpus();
    auto reader = axon::task::start_thread([&] { burst.remote(); }, cpus.at(cpus.size() > 1 ? 1 : 0));
    axon::task::pin_current_thread(cpus.front());
    std::cout << "sample,remote,local,operations,elapsed_ns,remote_returns,return_batches";
    if (batches) std::cout << ",frame_batch,publishes,cas_retries,peak_batch_bytes";
    std::cout << '\n';
    for (unsigned r = 0; r <= 30; ++r) {
        if (batches) {
            constexpr std::array sizes{0U, 1U, 4U, 8U, 16U, 32U};
            for (unsigned i = 0; i < sizes.size(); ++i)
                burst.run(true, true, r, sizes[(i + r) % sizes.size()]);
            continue;
        }
        for (bool remote : {false, true}) {
            burst.run(r % 2 != 0, remote, r);
            burst.run(r % 2 == 0, remote, r);
        }
    }
    burst.phase.arrive_and_wait();
}
