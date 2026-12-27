// Single producer and one FIFO worker. Record completion in the callback,
// separately from observation by the producer after a full burst.
#include <axon/axon.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>

namespace {
using namespace axon;
using Tick = axon::clock::time_point;
using namespace std::chrono_literals;
using std::string_view;
using axon::clock;

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct Options {
    unsigned side = 16, bits = 32, depth = 1, queue = 1, batches = 120;
    string_view mode = "fixed";
    bool trace{};
};

auto ns(Tick a, Tick b) { return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count(); }

struct Sample { Tick begin, computing, computed, post, received, complete, observed; };

// This wrapper times the production template without changing libaxon.
struct Trace {
    bulk::LocalPeer& peer;
    Sample& row;
    bool on_worker_thread() const { return peer.on_worker_thread(); }
    auto try_prepare(std::size_t size, const bulk::Producer& fill) {
        auto measure = [&](auto bytes) {
            row.computing = clock::now();
            fill(bytes);
            row.computed = clock::now();
        };
        return peer.try_prepare(size, std::ref(measure));
    }
    auto ask_tracked(context ctx, bulk::Frame&& frame, task::detail::InFlight lease) {
        row.post = clock::now();
        return peer.ask_tracked(ctx, std::move(frame), std::move(lease));
    }
};

template<class T>
void bench(Options o) {
    constexpr unsigned warmup = 4;
    const auto count = (warmup + o.batches) * o.depth;
    const auto n = o.side;
    std::vector<T> a(n*n), b(n*n), reference(n*n), out(n*n);
    for (unsigned i = 0; i < n*n; ++i) {
        a[i] = T(int(i * 3 % 17) - 8);
        b[i] = T(int(i * 7 % 13) - 6);
    }
    // Small signed integer inputs keep the result exact even with FMA.
    for (unsigned i = 0; i < n; ++i)
        for (unsigned j = 0; j < n; ++j)
            for (unsigned k = 0; k < n; ++k) reference[i*n+j] += a[i*n+k] * b[k*n+j];
    std::vector<Sample> rows(count);
    std::vector<task::PipelineCompletion> pending(o.depth);
    const bool direct = o.mode == "direct", worker = o.mode == "worker";
    const bool fixed = worker || o.mode == "fixed" || o.mode == "local";
    auto op = numeric_options(AXON_NUMERIC_MATMUL, o.bits, n);
    op.provider = AXON_NUMERIC_AXON;
    op.m = op.k = n;
    op.slots = 1;
    const auto start = clock::now();
    device::Request req{op, Profile::embedded, direct ? Workload::frames : Workload::thread,
                        fixed ? PoolPolicy::required : PoolPolicy::automatic, o.depth};
    if (!direct) req.queue_slots = o.queue;
    req.managed_budget = std::make_shared<memory::MemoryBudget>(32u << 20);
    req.compute_on_worker = worker;
    const auto h = hardware::detect();
    auto plan = device::recommend(h, req);
    auto& opts = plan.options;
    opts.optimization = Optimization::manual;
    opts.calibration_budget_bytes = 0;
    opts.max_threads = 1;
    opts.backend = Parallel::serial;
    opts.local_frame_pool = o.mode == "local";
    if (!fixed) opts.memory_budget = 0;
    Runtime runtime(opts);
    const auto& initialized = runtime.initialize();
    const auto& math = initialized.numeric.front();
    const auto prepared = clock::now();
    unsigned next = 0;
    auto verify = [&](const void* data, std::size_t bytes) {
        auto& row = rows.at(next++);
        if (o.trace) row.received = clock::now();
        require(bytes == reference.size() * sizeof(T) && std::memcmp(data, reference.data(), bytes) == 0,
                "incorrect device result");
        if (o.trace) row.complete = clock::now();
        return next;
    };
    std::optional<bulk::LocalPeer> peer;
    std::optional<task::NumericPipeline> pipeline;
    std::optional<task::NumericWorker<T>> compute;
    bulk::Config cfg;
    if (!direct) {
        cfg = runtime.thread_config("device");
        if (worker) {
            compute.emplace(math, cfg, [&](context, std::span<const T> data) {
                return verify(data.data(), data.size_bytes());
            });
        } else {
            if (o.mode == "legacy") {
                cfg.max_bytes = cfg.inline_bytes = 65536;
                cfg.frame_pool = {{65536,8,8}};
            } else if (o.mode == "frame") {
                cfg.frame_pool = {{plan.frame_payload_bytes / o.depth, o.depth, o.depth}};
            }
            peer.emplace(cfg, [&](context, bulk::Bytes bytes) { return verify(bytes.data(), bytes.size()); });
            pipeline.emplace(math, o.depth, opts.managed_budget);
        }
    }
    const auto ready = clock::now();
    auto run = [&](unsigned batch) {
        const auto first = batch * o.depth;
        for (unsigned j = 0; j < o.depth; ++j) {
            auto& row = rows[first+j];
            row.begin = clock::now();
            if (direct) {
                row.computing = row.begin;
                require(math.execute(a.data(), a.size(), b.data(), b.size(), out.data(), out.size()) == AXON_OK,
                        "direct execution failed");
                if (o.trace) row.computed = clock::now();
                verify(out.data(), out.size()*sizeof(T));
                row.observed = clock::now();
                continue;
            }
            const auto ctx = context::for_timeout(5s);
            if (worker) {
                auto frame = compute->try_prepare(a,b);
                require(frame.has_value(), "input storage unavailable");
                if (o.trace) row.post = clock::now();
                pending[j] = compute->submit(ctx, std::move(*frame)).value();
            } else if (o.trace) {
                Trace trace{*peer, row};
                pending[j] = pipeline->submit<T>(trace,ctx,a,b).value();
            } else pending[j] = pipeline->submit<T>(*peer,ctx,a,b).value();
        }
        if (!direct) for (unsigned j = 0; j < o.depth; ++j) {
            const auto reply = pending[j].get();
            require(reply && reply->reply == first + j + 1, "missing or unordered completion");
            rows[first+j].observed = clock::now();
        }
    };
    for (unsigned i = 0; i < warmup; ++i) run(i);
    const auto warmed = clock::now();
    rusage before{}, after{};
    require(getrusage(RUSAGE_SELF, &before) == 0, "getrusage");
    for (unsigned i = warmup; i < warmup + o.batches; ++i) run(i);
    require(getrusage(RUSAGE_SELF, &after) == 0, "getrusage");
    require(next == count, "incorrect completion count");
    if (peer) for (const auto& pool : {peer->frame_pool_stats(),peer->request_pool_stats()})
        if (pool) require(!pool->growths && !pool->misses && pool->hits == count, "unexpected pool use");
    const auto stats = runtime.budget_stats().value();
    require(stats.failures == 0, "memory budget exceeded");
    const auto payload = cfg.frame_pool.empty() ? 0 : cfg.frame_pool[0].initial * cfg.frame_pool[0].bytes;
    std::cout << R"({"mode":")" << o.mode << R"(","precision":)" << o.bits << R"(,"side":)" << n
              << R"(,"depth":)" << o.depth << R"(,"queue":)" << (direct ? 0 : o.queue)
              << R"(,"kernel":")" << math.kernel_name() << R"(","hardware_key":")" << device::hardware_key(h)
              << R"(","runtime_build":")" << device::runtime_build_id() << R"(","math_build":")" << axon_math_build_id()
              << R"(","frame_payload_bytes":)" << payload << R"(,"request_slots":)" << cfg.request_slots
              << R"(,"worker_workspace_bytes":)" << plan.worker_workspace_bytes
              << R"(,"peak_managed_bytes":)" << stats.peak_bytes << R"(,"peak_rss_kib":)" << after.ru_maxrss
              << R"(,"faults":)" << (after.ru_minflt-before.ru_minflt + after.ru_majflt-before.ru_majflt)
              << R"(,"context_switches":)" << (after.ru_nvcsw-before.ru_nvcsw + after.ru_nivcsw-before.ru_nivcsw)
              << R"(,"prepare_ns":)" << ns(start,prepared) << R"(,"worker_setup_ns":)" << ns(prepared,ready)
              << R"(,"warmup_ns":)" << ns(ready,warmed) << R"(,"first_observed_ns":)" << ns(start,rows[0].observed);
    const unsigned offset = warmup * o.depth;
    std::int64_t elapsed = 0;
    for (unsigned i = offset; i < count; i += o.depth)
        elapsed += ns(rows[i].begin, rows[i+o.depth-1].observed);
    std::cout << R"(,"elapsed_ns":)" << elapsed;
    auto series = [&](string_view name, auto duration) {
        std::cout << ",\"" << name << "\":[";
        for (unsigned i = offset; i < count; ++i)
            std::cout << (i == offset ? "" : ",") << duration(rows[i]);
        std::cout << ']';
    };
    series("observed_ns", [](auto& s){ return ns(s.begin,s.observed); });
    if (o.trace) {
        if (!worker) series("compute_ns", [](auto& s){ return ns(s.computing,s.computed); });
        if (!direct) series(worker ? "post_to_result_ns" : "post_to_handler_ns",
                            [](auto& s){ return ns(s.post,s.received); });
        std::cout << R"(,"first_callback_ns":)" << ns(start,rows[0].complete);
        series("verify_ns", [](auto& s){ return ns(s.received,s.complete); });
        series("callback_ns", [](auto& s){ return ns(s.begin,s.complete); });
        series("collection_ns", [](auto& s){ return ns(s.complete,s.observed); });
    }
    std::cout << "}\n";
}
}

int main(int argc, char** argv) try {
    Options o;
    for (int i = 1; i < argc; ++i) {
        string_view arg = argv[i];
        auto next = [&]() -> string_view {
            if (++i == argc) throw std::invalid_argument("missing value");
            return argv[i];
        };
        auto number = [&] {
            auto s = next();
            unsigned n{};
            const auto end = s.data()+s.size();
            auto parsed = std::from_chars(s.data(),end,n);
            require(parsed.ec == std::errc{} && parsed.ptr == end && n, "invalid number");
            return n;
        };
        if (arg == "--mode") o.mode = next();
        else if (arg == "--side") o.side = number();
        else if (arg == "--precision") o.bits = number();
        else if (arg == "--depth") o.depth = number();
        else if (arg == "--queue") o.queue = number();
        else if (arg == "--batches") o.batches = number();
        else if (arg == "--trace") o.trace = true;
        else throw std::invalid_argument("unknown device benchmark option");
    }
    require(o.mode == "direct" || o.mode == "worker" || o.mode == "legacy" || o.mode == "heap" ||
            o.mode == "frame" || o.mode == "fixed" || o.mode == "local", "invalid mode");
    require((o.bits == 32 || o.bits == 64) && (o.side == 16 || o.side == 32 || o.side == 64) &&
            o.batches <= 10000 && o.depth <= 8 && o.queue >= o.depth && o.queue <= 32 &&
            (o.mode != "direct" || o.depth == 1), "invalid benchmark configuration");
    if (o.bits == 32) bench<float>(o);
    else bench<double>(o);
} catch (const std::exception& e) {
    std::cerr << "axon_device_bench: " << e.what() << '\n';
    return 1;
}
