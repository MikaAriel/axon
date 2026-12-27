// One allocator gives each reader a full burst. Readers verify the payload
// in place, then perform the final releases concurrently. The next burst
// starts only after the allocator has collected all remote returns.
#include <axon/hardware.hpp>
#include <axon/memory/pool.hpp>
#include <axon/task/thread.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <latch>
#include <set>
#include <stdexcept>
#include <string_view>

namespace {
using namespace axon;
using memory::Pool;
using Clock = std::chrono::steady_clock;
using Count = std::uint64_t;
constexpr std::array modes{"shared", "dedicated", "batched"};
enum Mode : unsigned { shared, dedicated, batched };
struct Sample { Count total, fill, wait, release, drain, pending, publishes; };

Count ns(Clock::time_point end, Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

struct Topology {
    std::vector<int> cpus;
    bool known{true};
    explicit Topology(const hardware::Profile& hw) {
        std::set<std::pair<int, int>> seen;
        for (int cpu : hw.cpus) {
            auto dir = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
            int package, core;
            if (!(std::ifstream(dir + "physical_package_id") >> package) ||
                !(std::ifstream(dir + "core_id") >> core) || package < 0 || core < 0) {
                cpus = hw.cpus;
                known = false;
                break;
            }
            if (seen.emplace(package, core).second) cpus.push_back(cpu);
        }
        if (cpus.empty()) throw std::runtime_error("empty CPU mask");
    }
};

struct alignas(64) Reader {
    Pool pool;
    std::vector<bulk::Frame> frames;
    std::vector<const std::byte*> addresses;
    Count release_ns{}, publishes{};
    bool ok{true};
    Reader(Pool p, unsigned held) : pool(std::move(p)), frames(held), addresses(held) {}

    bool fill(unsigned bytes, unsigned seed) {
        for (unsigned i = 0; i < frames.size(); ++i) {
            auto buffer = pool.try_acquire(bytes);
            if (!buffer) return false;
            auto data = buffer->bytes();
            std::memset(data.data(), (seed + i) % 255 + 1, bytes);
            addresses[i] = data.data();
            frames[i] = std::move(*buffer).freeze();
        }
        return true;
    }

    void consume(unsigned bytes, unsigned seed, Mode mode) {
        for (unsigned i = 0; i < frames.size(); ++i) {
            auto data = frames[i].bytes();
            if (data.size() != bytes || data.data() != addresses[i] ||
                data.front() != std::byte((seed + i) % 255 + 1) ||
                std::memcmp(data.data(), data.data() + 1, bytes - 1) != 0)
                ok = false;
        }
        const auto start = Clock::now();
        if (mode == batched) {
            auto stats = pool.release_frames(frames);
            if (!stats || stats->final_releases != frames.size()) ok = false;
            else publishes = stats->publishes;
        } else {
            for (auto& frame : frames) frame = {};
            publishes = mode == shared ? 0 : frames.size();
        }
        release_ns = ns(Clock::now(), start);
    }
};

struct Run {
    const Topology& topo;
    unsigned workers, held, bytes;
    Mode mode;
    std::vector<Sample> samples;
    Count setup{}, reserved{}, peak{}, misses{}, growths{}, drains{};

    void measure(unsigned warmup) {
        const auto start = Clock::now();
        std::vector<Reader> readers;
        readers.reserve(workers);
        for (unsigned i = 0; i < workers; ++i) {
            const unsigned slots = mode == shared ? workers * held : held;
            auto pool = mode != shared ? Pool::local({{bytes, slots, slots}}) :
                        i == 0 ? Pool{{bytes, slots, slots}} : readers.front().pool;
            readers.emplace_back(std::move(pool), held);
        }
        const unsigned owners = mode == shared ? 1 : workers;
        std::barrier phase(workers + 1);
        std::latch ready(1);
        bool started = false, done = false;
        unsigned round = 0;
        std::vector<std::jthread> threads;
        // Keep every reader out of the barrier until all pins succeeded.
        try {
            threads.reserve(workers);
            for (unsigned i = 0; i < workers; ++i) {
                threads.push_back(task::start_thread([&, i] {
                    ready.wait();
                    if (!started) return;
                    for (;;) {
                        phase.arrive_and_wait();
                        if (done) return;
                        readers[i].consume(bytes, round + i, mode);
                        phase.arrive_and_wait();
                    }
                }, topo.cpus[(i + 1) % topo.cpus.size()]));
            }
            task::pin_current_thread(topo.cpus.front());
        } catch (...) {
            ready.count_down();
            throw;
        }
        started = true;
        ready.count_down();
        setup = ns(Clock::now(), start);
        const auto blocks = Count(workers) * held;
        auto finish = [&] {
            done = true;
            phase.arrive_and_wait();
            threads.clear();
        };
        Count previous = 0;
        try {
            for (; round < samples.size() + warmup; ++round) {
                const auto begin = Clock::now();
                for (unsigned i = 0; i < workers; ++i)
                    if (!readers[i].fill(bytes, round + i))
                        throw std::runtime_error("unexpected pool exhaustion");
                // Exercise the hard capacity during warm-up, then exclude
                // that one deliberate miss per pool from recorded counters.
                if (!round) {
                    for (unsigned i = 0; i < owners; ++i) {
                        auto extra = readers[i].pool.try_acquire(bytes);
                        if (extra || extra.error() != status::busy)
                            throw std::runtime_error("fixed pool exceeded capacity");
                    }
                }
                const auto filled = Clock::now();
                phase.arrive_and_wait();
                phase.arrive_and_wait();
                const auto returned = Clock::now();
                Count remote = 0;
                for (unsigned i = 0; i < owners; ++i) {
                    const auto s = readers[i].pool.stats();
                    remote += s.remote_returns;
                    if (s.in_use_blocks || s.in_use_bytes || s.growths || s.misses != 1 ||
                        s.hits != (round + 1) * Count(held) * (workers / owners))
                        throw std::runtime_error("incorrect pool accounting");
                }
                const auto end = Clock::now();
                // No acquisition or stats() between publish and the barrier.
                // The delta therefore counts exactly the blocks just drained.
                Sample sample{ns(end, begin), ns(filled, begin), ns(returned, filled), 0,
                              ns(end, returned), remote - previous, 0};
                previous = remote;
                for (const auto& reader : readers) {
                    if (!reader.ok) throw std::runtime_error("frame identity, contents or release failed");
                    sample.release = std::max(sample.release, reader.release_ns);
                    sample.publishes += reader.publishes;
                }
                const auto batch = mode == batched ? Pool::max_frame_batch : 1;
                if (sample.pending != (mode == shared ? 0 : blocks) ||
                    sample.publishes != (mode == shared ? 0 : workers * ((held + batch - 1) / batch)))
                    throw std::runtime_error("incorrect remote return accounting");
                if (round >= warmup) samples[round - warmup] = sample;
            }
        } catch (...) {
            finish();
            throw;
        }
        finish();
        for (unsigned i = 0; i < owners; ++i) {
            const auto s = readers[i].pool.stats();
            reserved += s.reserved_bytes;
            peak += s.peak_bytes;
            misses += s.misses - 1;
            growths += s.growths;
            drains += s.return_batches;
        }
        if (peak != blocks * bytes || reserved != peak ||
            drains != (mode == shared ? 0 : workers * Count(round)))
            throw std::runtime_error("incorrect pool reservation or drain count");
        if (mode != shared) drains -= workers * Count(warmup);
    }

    void report(const hardware::Profile& hw, std::ofstream& raw) const {
        auto key = [&](std::ostream& out) {
            out << modes[mode] << ',' << workers << ',' << held << ',' << bytes;
        };
        if (raw.is_open()) {
            unsigned index = 0;
            for (auto s : samples) {
                key(raw);
                raw << ',' << index++ << ',' << s.total << ',' << s.fill << ',' << s.wait << ','
                    << s.release << ',' << s.drain << ',' << s.pending << ',' << s.publishes << '\n';
            }
        }
        key(std::cout);
        std::cout << ',' << samples.size() << ',' << setup << ',' << reserved << ',' << peak
                  << ',' << misses << ',' << growths << ',' << drains << ',' << samples.front().pending
                  << ',' << samples.front().publishes << ",0," << hw.hypervisor << ',' << topo.known
                  << ',' << (workers < topo.cpus.size()) << ',' << topo.cpus.front();
        for (unsigned i = 0; i < workers; ++i)
            std::cout << '+' << topo.cpus[(i + 1) % topo.cpus.size()];
        std::vector<Count> values(samples.size());
        for (auto member : {&Sample::total, &Sample::fill, &Sample::wait, &Sample::release, &Sample::drain}) {
            std::ranges::transform(samples, values.begin(), [member](Sample s) { return s.*member; });
            std::ranges::sort(values);
            for (unsigned pct : {50, 99, 100}) std::cout << ',' << values[(values.size() * pct - 1) / 100];
        }
        std::cout << '\n';
    }
};

unsigned number(std::string_view value) {
    unsigned n;
    auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !n || n > 1000000)
        throw std::invalid_argument("expected a number from 1 to 1000000");
    return n;
}
} // namespace

int main(int argc, char** argv) try {
    unsigned rounds = 1000, requested = 0;
    bool check = false;
    std::ofstream raw;
    raw.exceptions(std::ios::badbit | std::ios::failbit);
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--check" && argc == 2) check = true;
        else if (flag == "--iterations" && i + 1 < argc) rounds = number(argv[++i]);
        else if (flag == "--workers" && i + 1 < argc) requested = number(argv[++i]);
        else if (flag == "--samples" && i + 1 < argc) raw.open(argv[++i]);
        else throw std::invalid_argument("usage: axon_pool_scaling_bench [--check | "
                                         "[--iterations N] [--workers N] [--samples FILE]]");
    }
    const auto hw = hardware::detect();
    const Topology topo(hw);
    const unsigned limit = std::max(1u, static_cast<unsigned>(topo.cpus.size() - 1));
    if (requested > limit) throw std::invalid_argument("worker count exceeds CPU allowance");
    std::set<unsigned> widths{1, 2, 4, limit};
    if (requested) widths = {requested};
    if (check) {
        rounds = 4;
        widths = {1, std::min(2u, limit)};
    }
    std::cout << "mode,workers,held_per_worker,frame_bytes,iterations,setup_ns,reserved_bytes,"
                 "peak_bytes,misses,growths,drains,pending_per_burst,publishes_per_burst,"
                 "handoff_copy_bytes,hypervisor,topology_known,distinct_cpus,cpus";
    for (auto label : {"total", "fill", "wait", "release", "drain"})
        for (auto stat : {"p50", "p99", "max"}) std::cout << ',' << label << '_' << stat << "_ns";
    std::cout << '\n';
    if (raw.is_open())
        raw << "mode,workers,held_per_worker,frame_bytes,iteration,total_ns,fill_ns,wait_ns,"
               "release_ns,drain_ns,pending,publishes\n";
    unsigned order = 0;
    for (unsigned workers : widths) {
        if (workers > limit) continue;
        for (unsigned bytes : {1024, 8192}) {
            for (unsigned held : {1, 8, 64}) {
                for (unsigned m = 0; m < modes.size(); ++m) {
                    Run run{topo, workers, held, bytes, Mode((order + m) % modes.size()),
                            std::vector<Sample>(rounds)};
                    std::exception_ptr error;
                    // Pin inside a disposable thread to preserve the original mask.
                    std::jthread([&] {
                        try { run.measure(check ? 1 : 8); }
                        catch (...) { error = std::current_exception(); }
                    }).join();
                    if (error) std::rethrow_exception(error);
                    run.report(hw, raw);
                }
                ++order;
            }
        }
    }
    if (raw.is_open()) raw.close();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
