#include <axon/runtime.hpp>
#include <axon/task/thread.hpp>
#include "../src/runtime_detail.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <thread>

namespace {
using namespace axon;
using namespace std::chrono_literals;
using Values = std::array<std::int64_t, 6>;
void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("batch check line " + std::to_string(at.line()));
}
struct Batch {
    Values input{1, -3, 0, 0, 5, -1}, seed{9, -5, 8}, a{}, b{};
    axon_i64_view_v1 view{sizeof(view), 1, input.data(), sizeof(input), 2, 3, 24, 8};
    std::array<MathJob, 2> jobs{{{view, seed.data(), 3, a.data(), 6},
                                 {view, seed.data(), 3, b.data(), 6}}};
    unsigned run(const Runtime& rt) {
        a.fill(-1);
        b.fill(-1);
        const auto result = rt.run_batch(jobs);
        check(result.status == AXON_OK && a == Values{1, 0, 8, 1, 5, 8} && a == b);
        return result.threads;
    }
};
struct Dir {
    char path[64] = "/tmp/axon-shapes-XXXXXX";
    Dir() { check(mkdtemp(path)); }
    ~Dir() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};

void aliases() {
    Runtime rt({.backend = Parallel::serial});
    rt.initialize();
    Batch batch;
    const auto original = batch.jobs;
    auto& jobs = batch.jobs;
    auto reject = [&](int code) {
        check(rt.fill_forward_batch(jobs) == code);
        check(batch.a == Values{} && batch.b == Values{});
        jobs = original;
    };
    check(rt.fill_forward_batch({}) == AXON_BAD_LAYOUT);
    jobs[1].output_count = 5;
    reject(AXON_BAD_LAYOUT);
    jobs[1].output = batch.a.data();
    reject(AXON_ALIAS);
    jobs[1].input.data = batch.a.data();
    reject(AXON_ALIAS);
    jobs[0].seed = batch.b.data() + 1;
    reject(AXON_ALIAS);
    jobs[0].output = reinterpret_cast<std::int64_t*>(&jobs[1]);
    reject(AXON_ALIAS);
    check(batch.run(rt) == 1);
    jobs[1].seed = nullptr;
    jobs[1].seed_count = 0;
    check(rt.fill_forward_batch(jobs) == AXON_OK && batch.b[2] == 0 && batch.b[5] == 0);
}

void shapes() {
    Dir dir;
    const MathShape strided{8, 257, 10280, 40, 1, 1};
    const MathShape pair{2, 3, 24, 8, 1, 2};
    RuntimeOptions o{.profile = Profile::embedded, .cache_directory = dir.path,
                     .max_threads = 2, .shapes = {strided, pair}};
    auto p = Runtime(o).initialize();
    check(p.cache == CacheStatus::written && p.shape_count == 2);
    check(p.shapes[0].workspace_bytes == 117160 && p.shapes[0].candidate == math::Kernel::mask);
    for (const auto& s : p.shapes[0].distributions) check(s.pairs == 20);
    const benchmark::Samples win{100, 110, 75, 90, 19, 20};
    p.shapes[0].distributions.fill(win);
    if (p.thread_limit > 1) {
        p.shapes[1].parallel[0] = win;
        p.shapes[1].dispatch[0] = {100, 110, 75, 115, 19, 20};
        check(detail::save_samples(o, p));
        Runtime reject_tail(o);
        check(reject_tail.initialize().cache == CacheStatus::hit && reject_tail.selection(pair).threads == 1);
        p.shapes[1].dispatch[0] = win;
    }
    check(detail::save_samples(o, p));
    Runtime cached(o);
    check(cached.initialize().cache == CacheStatus::hit);
    check(cached.selection(strided).kernel == math::Kernel::mask);
    check(cached.selection(pair).threads == p.thread_limit);
    auto other = strided;
    other.seeded = 0;
    check(cached.selection(other).kernel == math::Kernel::baseline);
    ++other.rows;
    o.shapes[0] = other;
    check(Runtime(o).initialize().cache == CacheStatus::written);
    o.shapes[0] = strided;
    p.shapes[0].distributions[0] = {100, 110, 125, 140, 1, 20};
    check(detail::save_samples(o, p));
    check(Runtime(o).initialize().shapes[0].kernel == math::Kernel::baseline);
    o.calibration_budget_bytes = 117159;
    check(Runtime(o).initialize().shapes[0].skipped);
    check(Runtime(o).initialize().cache == CacheStatus::hit);
    Batch batch;
    check(batch.run(cached) == 1);
    const auto n = batch.run(cached);
    check(n == 1 || n == 2);
    std::this_thread::sleep_for(6ms);
    check(batch.run(cached) == 1);
    o.shapes = {pair, pair};
    try { Runtime(o).initialize(); check(false); } catch (const std::invalid_argument&) {}
    o.shapes = {{UINT64_MAX, 17, 136, 8, 0, 1}};
    try { Runtime(o).initialize(); check(false); } catch (const std::invalid_argument&) {}
    o.shapes = {{1, 17, 8, 8, 0, 1}};
    try { Runtime(o).initialize(); check(false); } catch (const std::invalid_argument&) {}
}

void parallel() {
    RuntimeOptions force{.optimization = Optimization::manual, .backend = Parallel::tbb,
                         .max_threads = 2};
    Runtime forced(force);
#ifdef EXPECT_TBB
    const auto& p = forced.initialize();
    check(!p.tbb_version.empty() && p.thread_limit <= 2);
    Batch batch;
    check(batch.run(forced) == p.thread_limit);
    auto worker = [&] {
        Batch local;
        for (unsigned i = 0; i < 100; ++i) check(local.run(forced) == p.thread_limit);
    };
    std::thread a(worker), b(worker);
    a.join(); b.join();
    if (p.hardware.cpus.size() > 1) {
        auto limited = task::start_thread([&] {
            check(batch.run(forced) == 1);
            check(!forced.refresh_limits());
        }, p.hardware.cpus.front());
        limited.join();
        check(batch.run(forced) == 1);
    }
    // Exercise destruction of the last arena while process-wide workers linger.
    for (int i = 0; i < 5; ++i) {
        Runtime next(force);
        next.initialize();
        check(batch.run(next) == next.plan().thread_limit);
    }
#else
    bool rejected = false;
    try { forced.initialize(); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected);
    Runtime fallback;
    check(fallback.initialize().tbb_version.empty());
    Batch batch;
    check(batch.run(fallback) == 1);
#endif
    force.pool_policy = PoolPolicy::required;
    force.memory_budget = 1024;
    try { Runtime(force).initialize(); check(false); } catch (const std::invalid_argument&) {}
}
} // namespace

int main() {
    aliases();
    shapes();
    parallel();
    std::cout << "PASS batch preflight, cache, backend selection, idle fallback and lifespan\n";
}
