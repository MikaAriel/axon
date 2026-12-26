// Synthetic bursts. Includes handoff and waiting in the remote case.
// Invoke under taskset with two allowed CPUs to pin the producer and reader.
#include <axon/memory.hpp>
#include <axon/task/thread.hpp>

#include <array>
#include <barrier>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {
using axon::bulk::Frame;
using axon::memory::Pool;
constexpr unsigned batch = 32, rounds = 256;
constexpr std::size_t bytes = 1024;

struct Burst {
    std::array<Frame, batch> frames;
    std::barrier<> phase{2};

    void release() {
        for (const auto& frame : frames)
            if (frame.bytes().size() != bytes || frame.bytes().front() != std::byte{7} ||
                frame.bytes().back() != std::byte{})
                throw std::runtime_error("incorrect frame contents");
        for (auto& frame : frames) frame = {};
    }
    void remote() {
        for (;;) {
            phase.arrive_and_wait();
            if (frames.front().bytes().empty()) break;
            release();
            phase.arrive_and_wait();
        }
    }
    void run(bool local, bool remote, unsigned sample) {
        Pool pool = local ? Pool::local({{bytes, batch, batch}}) : Pool{{bytes, batch, batch}};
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
        if (sample)
            std::cout << sample << ',' << remote << ',' << local << ',' << batch * rounds << ','
                      << ns.count() << ',' << s.remote_returns << ',' << s.return_batches << '\n';
    }
};
}  // namespace

int main() {
    Burst burst;
    const auto cpus = axon::task::allowed_cpus();
    auto reader = axon::task::start_thread([&] { burst.remote(); }, cpus.at(cpus.size() > 1 ? 1 : 0));
    axon::task::pin_current_thread(cpus.front());
    std::cout << "sample,remote,local,operations,elapsed_ns,remote_returns,return_batches\n";
    for (unsigned r = 0; r <= 30; ++r) {
        for (bool remote : {false, true}) {
            burst.run(r % 2 != 0, remote, r);
            burst.run(r % 2 == 0, remote, r);
        }
    }
    burst.phase.arrive_and_wait();
}
