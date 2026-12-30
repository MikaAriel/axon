#include <axon/axon.hpp>
#include "../src/runtime_detail.hpp"
#ifdef AXON_LOCAL_RUNTIME
#include <axon/net/local.hpp>
using TestPeer = axon::bulk::LocalPeer;
#elif !defined(AXON_NO_BULK)
#include <axon/net/peer.hpp>
#ifdef AXON_HAS_LOCAL
#include <axon/net/local.hpp>
#endif
using TestPeer = axon::bulk::Peer;
#endif
#if !defined(AXON_NO_BULK) || defined(AXON_LOCAL_RUNTIME)
#include "../src/net/request_pool.hpp"
#endif

#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using namespace axon;
namespace fs = std::filesystem;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("runtime check at line " + std::to_string(at.line()));
}
void rejects(auto attempt) {
    try { attempt(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid argument");
}

struct Temp {
    char path[64] = "/tmp/axon-runtime-XXXXXX";
    Temp() { check(mkdtemp(path)); }
    ~Temp() { std::error_code ec; fs::remove_all(path, ec); }
};

void numeric_startup() {
    Temp dir;
    RuntimeOptions o{.cache_directory = dir.path, .numeric_only = true};
    auto rt = Runtime::start(o);
    const auto& p = rt.plan();
    check(&rt.initialize() == &p);
    rejects([] { (void)Runtime::start({.columns = 0}); });
    check(p.math_skipped && !p.math_samples.pairs && !p.shape_count && p.tbb_version.empty());
    check(!p.calibration_peak_bytes && p.thread_limit == 1 && fs::is_empty(dir.path));
    check(!p.calibration_incomplete && p.cache == CacheStatus::disabled);
    check(p.timings.hardware_ns && p.timings.total_ns >= p.timings.hardware_ns + p.timings.planning_ns);
    check(!p.timings.calibration_ns && !p.timings.cache_load_ns && !p.timings.cache_save_ns);
    rejects([&] { (void)rt.thread_config("invalid"); });
    o.backend = Parallel::tbb;
    rejects([&] { Runtime bad(o); });
    o.backend = Parallel::serial;
    o.shapes.push_back({8, 3, 24, 8, 0, 1});
    rejects([&] { Runtime bad(o); });
    using namespace std::chrono_literals;
    const auto past = context::for_timeout(-1s);
    check(past.deadline <= axon::clock::now());
    check(context::for_timeout(axon::clock::duration::max()).deadline == axon::clock::time_point::max());
    std::stop_source stop;
    auto ctx = context::for_timeout(5s, stop.get_token());
    stop.request_stop();
    check(ctx.deadline > axon::clock::now() && ctx.stop.stop_requested());
}

void decisions() {
    using tuner::faster;
    benchmark::Samples s{100, 200, 95, 200, 12, 20};
    check(faster(s, Profile::balanced) && faster(s, Profile::embedded));
    check(!faster(s, Profile::latency));
    s.candidate_p95_ns = 210;
    check(!faster(s, Profile::embedded) && faster(s, Profile::balanced));
    s.candidate_p95_ns = 220;
    check(!faster(s, Profile::balanced) && faster(s, Profile::throughput));
    s.candidate_p95_ns = 180;
    s.candidate_median_ns = 102;
    check(faster(s, Profile::latency) && !faster(s, Profile::balanced));
    s.wins = 11;
    check(!faster(s, Profile::latency));
    s.wins = 21;
    check(!faster(s, Profile::latency) && !faster({}, Profile::balanced));
}

void validation() {
    rejects([] { Runtime({.columns = 0}); });
    rejects([] { Runtime({.frame_bytes = 65537}); });
    rejects([] { Runtime({.simultaneous = 0}); });
    rejects([] { Runtime({.tune_affinity = true}); });
    rejects([] { Runtime({.tune_requests = true}); });
    rejects([] { Runtime({.local_frame_pool = true}); });
    rejects([] { Runtime({.thread_endpoint = ThreadEndpoint::peer}); });
    rejects([] { Runtime({.queue_slots = 1}); });
    rejects([] { Runtime({.workload = Workload::thread, .thread_endpoint = static_cast<ThreadEndpoint>(99)}); });
    rejects([] { Runtime({.simultaneous = 2, .workload = Workload::thread, .queue_slots = 1}); });
    rejects([] { Runtime({.workload = Workload::thread, .queue_slots = 33}); });
#ifndef AXON_HAS_LOCAL
    rejects([] { Runtime({.workload = Workload::thread, .thread_endpoint = ThreadEndpoint::local}); });
#endif
#ifndef AXON_HAS_BULK
    rejects([] { Runtime({.workload = Workload::thread, .thread_endpoint = ThreadEndpoint::peer}); });
#endif
    rejects([] { Runtime({.profile = static_cast<Profile>(100)}); });
    rejects([] { Runtime({.pool_policy = static_cast<PoolPolicy>(100)}); });
    rejects([] { Runtime({.pool_policy = PoolPolicy::required}).initialize(); });
    rejects([] { Runtime({.memory_budget = 129, .frame_bytes = 65, .simultaneous = 2}).initialize(); });
    rejects([] { Runtime({.memory_budget = 1u<<22, .frame_bytes = 65536, .simultaneous = 17}).initialize(); });
    Runtime manual({.optimization = Optimization::manual, .memory_budget = 65536});
    try {
        (void)manual.plan();
        throw std::runtime_error("read plan before initialization");
    } catch (const std::logic_error&) {}
    const auto& p = manual.initialize();
    check(!p.math_samples.pairs && !p.frame_samples.pairs && p.kernel == math::preferred());
    check(!p.pool && p.cache == CacheStatus::disabled && &manual.initialize() == &p);
    Runtime zero;
    check(!zero.initialize().frame_samples.pairs && !zero.plan().pool);
}

void verify_frames(const Runtime& runtime) {
    auto fill = [](auto out) { out[0] = std::byte{31}; };
    check(!runtime.try_frame(0, fill) && !runtime.try_frame(66, fill) && !runtime.try_frame(1, {}));
    auto first = runtime.try_frame(65, fill);
    auto second = runtime.try_frame(1, fill);
    check(first && second && first->bytes()[0] == std::byte{31} && first->bytes()[64] == std::byte{});
    if (runtime.plan().pool) {
        check(runtime.pool_stats()->in_use_blocks == 2 && runtime.pool_stats()->reserved_bytes == 256);
        const auto full = runtime.try_frame(65, fill);
        check(!full && full.error() == status::busy);
        *second = {};
        check(runtime.try_frame(65, fill).has_value());
    } else {
        check(!runtime.pool_stats() && runtime.try_frame(65, fill).has_value());
    }
    std::array<std::int64_t, 6> data{1, -5, 2, -9, 4, 0}, out{};
    axon_i64_view_v1 view{sizeof(view), 1, data.data(), sizeof(data), 2, 3, 24, 8};
    check(runtime.fill_forward(&view, nullptr, 0, out.data(), out.size()) == AXON_OK);
    check(out == std::array<std::int64_t, 6>{1, 0, 2, 1, 4, 2});
}

void required_frames() {
    for (auto mode : {Optimization::manual, Optimization::automatic}) {
        RuntimeOptions o{.optimization = mode, .memory_budget = 255, .columns = 3,
                         .frame_bytes = 65, .simultaneous = 2, .local_frame_pool = true,
                         .pool_policy = PoolPolicy::required, .calibration_budget_bytes = 0};
        rejects([&] { Runtime(o).initialize(); });
        for (auto budget : {256u, 257u}) {
            o.memory_budget = budget;
            Runtime r(o);
            const auto& p = r.initialize();
            check(p.pool && p.pool->bytes == 128 && p.pool->initial == 2 && p.pool->limit == 2);
            check(p.reserved_payload_bytes == 256 && !p.request_slots && !p.calibration_peak_bytes);
            check(!p.math_samples.pairs && !p.frame_samples.pairs && !p.frame_skipped);
            verify_frames(r);
            auto frame = r.try_frame(1, [](auto) {}).value();
            auto worker = task::start_thread([&r, retained = std::move(frame)]() mutable {
                const auto wrong_thread = r.try_frame(1, [](auto) {});
                check(!wrong_thread && wrong_thread.error() == status::invalid);
                retained = {};
            });
            worker.join();
            const auto stats = r.pool_stats().value();
            check(stats.remote_returns == 1 && !stats.in_use_blocks && !stats.growths);
            check(r.try_frame(1, [](auto) {}).has_value());
        }
    }
}

void calibration_limits() {
    Temp dir;
    RuntimeOptions o{.memory_budget = 256, .columns = 256, .frame_bytes = 65,
                     .simultaneous = 2, .cache_directory = dir.path,
                     .calibration_budget_bytes = 0};
    const auto off = Runtime(o).initialize();
    check(!off.calibration_peak_bytes && !off.reserved_payload_bytes && !off.frame_samples.pairs);
    check(off.frame_skipped && !off.pool && off.cache == CacheStatus::disabled && fs::is_empty(dir.path));
    check(off.math_skipped == (off.candidate != math::Kernel::baseline));
    constexpr auto frames = 256 + 2 * (65 + sizeof(bulk::Frame));
    for (auto cap : {frames - 1, frames, frames + 1}) {
        o.calibration_budget_bytes = cap;
        const auto p = Runtime(o).initialize();
        check(p.frame_skipped == (cap < frames) && p.calibration_peak_bytes <= cap);
        check(p.frame_samples.pairs == (cap < frames ? 0u : 20u));
        check(p.reserved_payload_bytes == (p.pool ? 256u : 0u));
        check(p.cache == CacheStatus::written && !p.math_samples.pairs);
        const auto cached = Runtime(o).initialize();
        check(cached.cache == CacheStatus::hit && cached.frame_skipped == p.frame_skipped);
    }
    o.memory_budget = 0;
    const auto math_bytes = 8 * o.columns * sizeof(std::int64_t) * 3;
    for (auto cap : {math_bytes - 1, math_bytes, math_bytes + 1}) {
        o.calibration_budget_bytes = cap;
        const auto p = Runtime(o).initialize();
        const bool supported = p.candidate != math::Kernel::baseline;
        check(p.math_skipped == (supported && cap < math_bytes));
        check(p.math_samples.pairs == (supported && cap >= math_bytes ? 20u : 0u));
        check(p.calibration_peak_bytes <= cap);
    }
    o.pool_policy = PoolPolicy::required;
    o.memory_budget = 256;
    const auto p = Runtime(o).initialize();
    check(p.pool && p.reserved_payload_bytes == 256 && !p.frame_samples.pairs);
    check(Runtime(o).initialize().cache == CacheStatus::hit);
}

void local() {
    Temp dir;
    RuntimeOptions o{.memory_budget = 256, .columns = 3, .frame_bytes = 65, .simultaneous = 2,
                     .cache_directory = dir.path};
    Runtime first(o);
    const auto& p = first.initialize();
    check(p.cache == CacheStatus::written && p.frame_samples.pairs == 20 && math::supported(p.kernel));
    const auto key = detail::cache::identity(o, p);
    auto distinguish = [&](auto edit) {
        auto changed = p;
        edit(changed.hardware);
        check(detail::cache::identity(o, changed) != key);
    };
    distinguish([](auto& h) { h.abi += " other"; });
    distinguish([](auto& h) { h.machine += " other"; });
    distinguish([](auto& h) { h.vfp = !h.vfp; });
    distinguish([](auto& h) { h.atomic64_lock_free = !h.atomic64_lock_free; });
    distinguish([](auto& h) { h.compatible.emplace_back("test, other board"); });
    check(p.math_samples.pairs == (p.candidate == math::Kernel::baseline ? 0u : 20u));
    check(p.pool.has_value() == tuner::faster(p.frame_samples, o.profile));
    verify_frames(first);
    Runtime loaded(o);
    const auto& cached = loaded.initialize();
    check(cached.cache == CacheStatus::hit && cached.kernel == p.kernel &&
          cached.frame_samples == p.frame_samples && cached.math_samples == p.math_samples);
    verify_frames(loaded);

    // A cache contains only timings. Force each decision deterministically in
    // the private fixture and verify actual allocation, dispatch and bounds.
    auto fixture = p;
    for (bool use : {true, false}) {
        fixture.frame_samples = use ? benchmark::Samples{100, 100, 60, 60, 20, 20}
                                    : benchmark::Samples{60, 60, 100, 100, 0, 20};
        if (p.math_samples.pairs) fixture.math_samples = fixture.frame_samples;
        check(detail::save_samples(o, fixture));
        Runtime r(o);
        const auto& plan = r.initialize();
        check(plan.cache == CacheStatus::hit && plan.pool.has_value() == use);
        check(plan.kernel == (use ? p.candidate : math::Kernel::baseline));
        verify_frames(r);
    }
    fixture.frame_samples.wins = 21;
    check(detail::save_samples(o, fixture));
    check(Runtime(o).initialize().cache == CacheStatus::written);
    const auto path = fs::directory_iterator(dir.path)->path();
    std::ofstream(path) << "corrupt";
    check(Runtime(o).initialize().cache == CacheStatus::written);
    std::ofstream(path, std::ios::app) << "extra";
    check(Runtime(o).initialize().cache == CacheStatus::written);
    auto other = o;
    ++other.columns;
    check(Runtime(other).initialize().cache == CacheStatus::written);
    check(Runtime(o).initialize().cache == CacheStatus::hit);
    other = o;
    other.retune = true;
    check(Runtime(other).initialize().cache == CacheStatus::written);
    other.cache_directory /= "missing";
    check(Runtime(other).initialize().cache == CacheStatus::unavailable);
    const auto* old = std::getenv("MALLOC_TRIM_THRESHOLD_");
    const std::string saved = old ? old : "";
    check(setenv("MALLOC_TRIM_THRESHOLD_", saved == "123456" ? "123457" : "123456", 1) == 0);
    check(Runtime(o).initialize().cache == CacheStatus::written);
    if (old) check(setenv("MALLOC_TRIM_THRESHOLD_", saved.c_str(), 1) == 0);
    else check(unsetenv("MALLOC_TRIM_THRESHOLD_") == 0);
    check(Runtime(o).initialize().cache == CacheStatus::hit);
    if (p.hardware.cpus.size() > 1) {
        CacheStatus status{};
        auto worker = task::start_thread([&] { status = Runtime(o).initialize().cache; },
                                         p.hardware.cpus.back());
        worker.join();
        check(status == CacheStatus::written);
        check(Runtime(o).initialize().cache == CacheStatus::hit);
    }
}

#if !defined(AXON_NO_BULK) || defined(AXON_LOCAL_RUNTIME)
void required_peer() {
    RuntimeOptions o{.optimization = Optimization::manual, .memory_budget = 8192,
                     .simultaneous = 8, .workload = Workload::thread,
                     .pool_policy = PoolPolicy::required, .calibration_budget_bytes = 0};
    Runtime r(o);
    const auto& p = r.initialize();
    check(p.pool && p.request_slots == 9 && p.reserved_payload_bytes == 10496);
    check(!p.calibration_peak_bytes && !r.pool_stats());
    const auto cfg = r.thread_config("sensor");
    check(cfg.target == "sensor" && cfg.frame_pool.size() == 1 && cfg.max_bytes == 1024 &&
          cfg.inline_bytes == 1024 && cfg.queue_slots == 8 && cfg.request_slots == 9);
    rejects([&] { (void)r.thread_config("bad name"); });
    auto budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    o.managed_budget = budget;
    Runtime managed(o);
    managed.initialize();
    bulk::Config bad;
    bad.target = "bounded";
    rejects([&] { managed.apply(bad); });
    check(!bad.managed_budget && bad.frame_pool.empty() && !bad.request_slots);
    bad.max_bytes = 1024;
    rejects([&] { managed.apply(bad); });
    check(!bad.managed_budget && bad.frame_pool.empty() && !bad.queue_slots);
    {
        auto valid = managed.thread_config("sensor");
        check(valid.managed_budget == budget && !budget->stats().reserved_bytes);
        TestPeer worker(valid, [](context, bulk::Bytes b) { return b.size(); });
        auto frame = worker.prepare(64, [](auto) {});
        auto reply = worker.ask(context::for_timeout(std::chrono::seconds(2)), std::move(frame));
        check(reply && reply->get().value().reply == 64 && budget->stats().reserved_bytes);
    }
    check(!budget->stats().reserved_bytes);
    bulk::Config c{.target = "bounded", .max_bytes = 1024, .peer_cpu = p.hardware.cpus.front()};
    for (auto slots : {7u, 9u}) {
        auto conflict = c;
        conflict.queue_slots = slots;
        rejects([&] { r.apply(conflict); });
        check(conflict.frame_pool.empty() && !conflict.request_slots);
    }
    auto conflict = c;
    conflict.request_slots = 8;
    rejects([&] { r.apply(conflict); });
    conflict = c;
    conflict.frame_pool = {{1024, 7, 8}};
    rejects([&] { r.apply(conflict); });
    check(!conflict.queue_slots && conflict.frame_pool.front().initial == 7);
    conflict = c;
    conflict.local_frame_pool = true;
    rejects([&] { r.apply(conflict); });
    conflict = c;
    conflict.peer_cpu = -1;
    rejects([&] { r.apply(conflict); });
    r.apply(c);
    r.apply(c);
    check(c.frame_pool.size() == 1 && c.frame_pool.front().initial == 8 &&
          c.frame_pool.front().limit == 8 && c.request_slots == 9 && c.queue_slots == 8 &&
          c.peer_cpu == p.hardware.cpus.front());
    TestPeer peer(c, [](context, bulk::Bytes bytes) { return bytes.size(); });
    check(peer.frame_pool_stats()->reserved_bytes + peer.request_pool_stats()->reserved_bytes ==
          p.reserved_payload_bytes);
    const auto fill = [](auto) {};
    const auto deadline = [] { return context{axon::clock::now() + std::chrono::seconds(5)}; };
    std::array<bulk::Frame, 8> frames;
    for (auto& f : frames) f = peer.prepare(1024, fill);
    const auto full = peer.try_prepare(1, fill);
    check(!full && full.error() == status::busy);
    frames = {};
    // A completed future still owns a slot until the caller releases it.
    std::array<bulk::Pending, 9> pending;
    for (auto& f : pending) {
        f = peer.ask(deadline(), peer.prepare(11, fill)).value();
        check(f.wait_until(deadline().deadline) == std::future_status::ready);
    }
    auto next = peer.prepare(12, fill);
    const auto rejected = peer.ask(deadline(), std::move(next));
    check(!rejected && rejected.error().reason == status::busy &&
          rejected.error().sent == delivery::not_sent && next.bytes().size() == 12);
    check(pending.front().get()->reply == 11);
    check(peer.ask(deadline(), std::move(next)).value().get()->reply == 12);
}

void peer_limits() {
    RuntimeOptions o{.memory_budget = 4096, .columns = 4096, .simultaneous = 4,
                     .workload = Workload::thread, .tune_affinity = true, .tune_requests = true};
    const auto bytes = 2 * (4096 + 5 * bulk::detail::request_bytes +
                            bulk::detail::queue_storage_bytes(4)) + 4 * sizeof(bulk::Pending);
    o.calibration_budget_bytes = bytes - 1;
    const auto skipped = Runtime(o).initialize();
    const bool affinity = skipped.hardware.worker_limit() > 1;
    check(skipped.frame_skipped && skipped.request_skipped && skipped.affinity_skipped == affinity);
    check(!skipped.frame_samples.pairs && !skipped.request_samples.pairs && !skipped.affinity_samples.pairs);
    check(!skipped.pool && !skipped.request_slots && !skipped.peer_cpu);
    o.calibration_budget_bytes = bytes;
    const auto exact = Runtime(o).initialize();
    check(exact.frame_samples.pairs == 20 && exact.request_samples.pairs == 20);
    check(exact.affinity_samples.pairs == (affinity ? 20u : 0u) && exact.calibration_peak_bytes == bytes);
    o.pool_policy = PoolPolicy::required;
    o.calibration_budget_bytes = 0;
    const auto required = Runtime(o).initialize();
    check(required.pool && required.request_slots == 5 && !required.calibration_peak_bytes);
    check(!required.frame_samples.pairs && !required.request_samples.pairs &&
          !required.frame_skipped && !required.request_skipped && required.affinity_skipped == affinity);
}

template<class Endpoint>
void endpoint_parity(ThreadEndpoint endpoint, const char* cache) {
    const auto cpu = task::allowed_cpus().front();
    auto budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    RuntimeOptions o{.memory_budget = 256, .frame_bytes = 256, .workload = Workload::thread,
                     .tune_requests = true, .cache_directory = cache, .managed_budget = budget,
                     .numeric_only = true, .worker_cpu = cpu, .thread_endpoint = endpoint};
    for (auto slots : {1u, 4u, 8u, 32u}) {
        o.queue_slots = slots;
        Runtime runtime(o);
        const auto& p = runtime.initialize();
        check(p.thread_endpoint == endpoint && p.queue_slots == slots && p.peer_cpu == cpu);
        check(p.frame_samples.pairs == 20 && p.request_samples.pairs == 20);
        check(p.cache == CacheStatus::written && p.timings.calibration_ns && p.timings.cache_save_ns);
        const auto cached = Runtime(o).initialize();
        check(cached.cache == CacheStatus::hit && !cached.timings.calibration_ns &&
              !cached.timings.cache_save_ns && cached.timings.cache_load_ns);
        const auto planned = 2 * (256 + 2 * bulk::detail::request_bytes +
                                  bulk::detail::queue_storage_bytes(slots)) + sizeof(bulk::Pending);
        check(p.calibration_peak_bytes == planned && !budget->stats().reserved_bytes);
        auto config = runtime.thread_config("parity");
        check(config.managed_budget == budget && config.peer_cpu == cpu && config.queue_slots == slots);
        bulk::Config mismatch{.target = "other", .max_bytes = 256, .inline_bytes = 256};
        mismatch.queue_slots = slots == 1 ? 2 : 1;
        rejects([&] { runtime.apply(mismatch); });
        Endpoint peer(config, [cpu](context, bulk::Bytes b) {
            check(task::allowed_cpus() == std::vector{cpu});
            return b.size();
        });
        auto result = peer.ask(context::for_timeout(std::chrono::seconds(2)), peer.prepare(256, [](auto) {}));
        check(result && result->get().value().reply == 256);
    }
    check(!budget->stats().reserved_bytes);
    o.managed_budget = std::make_shared<memory::MemoryBudget>(1);
    const auto low = Runtime(o).initialize();
    check(low.calibration_incomplete && low.cache == CacheStatus::unavailable &&
          !low.request_samples.pairs && !low.frame_samples.pairs && !o.managed_budget->stats().reserved_bytes);
}

void peer() {
    Temp dir;
    RuntimeOptions o{.memory_budget = 4096, .simultaneous = 4,
                     .workload = Workload::thread, .tune_affinity = true, .local_frame_pool = true,
                     .tune_requests = true, .cache_directory = dir.path};
    const auto mask = task::allowed_cpus();
    Runtime r(o);
    auto plan = r.initialize();
    check(plan.frame_samples.pairs == 20 && plan.cache == CacheStatus::written && !r.pool_stats());
#ifdef AXON_HAS_BULK
    check(plan.thread_endpoint == ThreadEndpoint::peer);
#else
    check(plan.thread_endpoint == ThreadEndpoint::local);
#endif
    check(plan.request_samples.pairs == 20);
    check(plan.affinity_samples.pairs == (plan.hardware.worker_limit() > 1 ? 20u : 0u));
    check(!r.try_frame(1, [](auto) {}));
    bulk::Config config;
    config.target = "test";
    rejects([&] { r.apply(config); });
    config.max_bytes = config.inline_bytes = 1024;
    config.transport = bulk::Transport::grpc;
    rejects([&] { r.apply(config); });
    config.transport = bulk::Transport::thread;
    plan.frame_samples = {100, 100, 70, 70, 20, 20};
    plan.request_samples = plan.frame_samples;
    if (plan.affinity_samples.pairs) plan.affinity_samples = plan.frame_samples;
    check(detail::save_samples(o, plan));
    Runtime cached(o);
    check(cached.initialize().cache == CacheStatus::hit);
    cached.apply(config);
    check(config.local_frame_pool && config.request_slots == 5);
    check(config.frame_pool.size() == 1 && config.frame_pool.front().limit == 4);
    check(config.peer_cpu.has_value() == static_cast<bool>(plan.affinity_samples.pairs));
    auto explicit_config = config;
    explicit_config.peer_cpu = mask.front();
    explicit_config.frame_pool.clear();
    explicit_config.local_frame_pool = false;
    explicit_config.request_slots = 0;
    cached.apply(explicit_config);
    check(explicit_config.frame_pool.empty() && explicit_config.peer_cpu == mask.front());
    if (mask.size() > 1) {
        bool stale_rejected = false;
        auto restricted = task::start_thread([&] {
            auto stale = config;
            stale.peer_cpu.reset();
            stale.frame_pool.clear();
            stale.local_frame_pool = false;
            stale.request_slots = 0;
            try { cached.apply(stale); }
            catch (const std::invalid_argument&) { stale_rejected = true; }
        }, mask.front());
        restricted.join();
        check(stale_rejected);
    }
    TestPeer worker(config, [&](context, bulk::Bytes bytes) {
        const auto expected = config.peer_cpu ? std::vector{*config.peer_cpu} : mask;
        check(task::allowed_cpus() == expected);
        return bytes.size();
    });
    auto frame = worker.prepare(1000, [](auto) {});
    auto pending = worker.ask({axon::clock::now() + std::chrono::seconds(5)}, std::move(frame));
    check(pending.has_value());
    auto reply = pending->get();
    check(reply && reply->reply == 1000 && worker.frame_pool_stats()->in_use_blocks == 0);
    check(task::allowed_cpus() == mask);
}
#endif
}  // namespace

int main() {
    numeric_startup();
    decisions();
    validation();
    required_frames();
    calibration_limits();
    local();
#if !defined(AXON_NO_BULK) || defined(AXON_LOCAL_RUNTIME)
    required_peer();
    peer_limits();
    Temp cache;
#ifdef AXON_HAS_LOCAL
    endpoint_parity<bulk::LocalPeer>(ThreadEndpoint::local, cache.path);
#endif
#ifdef AXON_HAS_BULK
    endpoint_parity<bulk::Peer>(ThreadEndpoint::peer, cache.path);
#endif
    peer();
#else
    rejects([] { Runtime({.workload = Workload::thread}); });
#endif
    std::cout << "PASS runtime calibration, caching, bounds and execution\n";
}
