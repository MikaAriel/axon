#include <axon/runtime.hpp>
#include <axon/task/thread.hpp>
#include "../src/runtime_detail.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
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

void numeric_batches() {
    Dir dir;
    RuntimeOptions options{.profile = Profile::throughput, .cache_directory = dir.path,
                           .max_threads = 4, .shapes = {{2, 3, 24, 8, 0, 1}}};
    options.managed_budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    Runtime rt(options);
    const auto& runtime = rt.initialize();
    auto shape = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    shape.m = shape.k = 2;
    shape.lda = 3;
    shape.axon_only = 1;
    auto op = rt.prepare_numeric(shape);
    for (auto count : {std::size_t{}, SIZE_MAX}) {
        try { (void)rt.prepare_numeric_batch(op, count); check(false); }
        catch (const std::invalid_argument&) {}
    }
    try { (void)rt.prepare_numeric_batch(op, 4, -1us); check(false); }
    catch (const std::invalid_argument&) {}
    std::array<NumericJob, 4> jobs;
    std::array<float, 8> out{};
    const float a[]{1,2,99,3,4}, b[]{2,3};
    for (std::size_t i = 0; i < jobs.size(); ++i)
        jobs[i] = {a, 5, b, 2, out.data() + 2*i, 2};
    const auto reserved = rt.budget_stats()->reserved_bytes;
    const auto plan = rt.prepare_numeric_batch(op, jobs.size(), 10us);
    check(plan.count() == jobs.size() && plan.idle() == 10us &&
          plan.threads() >= 1 && plan.threads() <= runtime.thread_limit);
    check(rt.budget_stats()->reserved_bytes == reserved);
    check(rt.run_numeric_batch(plan, std::span(jobs).first(3)).status == AXON_BAD_LAYOUT);
    jobs[2].b = out.data();
    check(rt.run_numeric_batch(plan, jobs).status == AXON_ALIAS && out.front() == 0);
    jobs[2].b = b;
    jobs[3].output = out.data() + 1;
    check(rt.run_numeric_batch(plan, jobs).status == AXON_ALIAS && out.front() == 0);
    jobs[3].output = out.data() + 6;
    for (int pass = 0; pass < 2; ++pass) {
        const auto result = rt.run_numeric_batch(plan, jobs);
        check(result.status == AXON_OK && result.threads == plan.threads());
        check(out == std::array<float, 8>{8,18,8,18,8,18,8,18});
        std::ranges::reverse(jobs);
        out.fill(0);
    }
    // Inputs in gaps between sorted outputs touch both interval boundaries.
    std::array<float, 16> gaps{};
    auto interleaved = jobs;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        gaps[4*i + 2] = 2;
        gaps[4*i + 3] = 3;
        interleaved[i].output = gaps.data() + 4*i;
        interleaved[i].b = gaps.data() + 4*i + 2;
    }
    interleaved[0].b = gaps.data() + 3;
    check(rt.run_numeric_batch(plan, interleaved).status == AXON_ALIAS && !gaps[0]);
    interleaved[0].b = gaps.data() + 2;
    check(rt.run_numeric_batch(plan, interleaved).status == AXON_OK);
    for (std::size_t i = 0; i < jobs.size(); ++i)
        check(gaps[4*i] == 8 && gaps[4*i+1] == 18 && gaps[4*i+2] == 2 && gaps[4*i+3] == 3);
    RuntimeOptions saved = options;
    saved.cache_only = true;
    Runtime cached(saved);
    cached.initialize();
    check(cached.run_numeric_batch(plan, jobs).status == AXON_BAD_LAYOUT);
    auto same = cached.prepare_numeric(shape);
    const auto reused = cached.prepare_numeric_batch(same, jobs.size(), 10us);
    check(reused.samples() == plan.samples() && reused.threads() == plan.threads());
    const auto miss = cached.prepare_numeric_batch(same, jobs.size(), 0us);
    check(miss.cache() != CacheStatus::hit && miss.threads() == 1 && !miss.samples()[0].pairs);
    check(cached.prepare_numeric_batch(same, 3, 10us).cache() != CacheStatus::hit);
    if (runtime.thread_limit > 1) {
        check(plan.cache() == CacheStatus::written && reused.cache() == CacheStatus::hit);
        check(plan.samples()[0].pairs == 20);
        if (runtime.thread_limit == 4) check(plan.samples()[1].pairs == 20);
    } else check(plan.threads() == 1 && !plan.samples()[0].pairs);
    for (const auto op_id : {AXON_NUMERIC_FFT, AXON_NUMERIC_IFFT, AXON_NUMERIC_RFFT, AXON_NUMERIC_IRFFT}) {
        auto f = numeric_options(op_id, 64, 32);
        f.provider = AXON_NUMERIC_AXON;
        auto fft = rt.prepare_numeric(f);
        auto batch = rt.prepare_numeric_batch(fft, 2);
        check(batch.threads() <= 2 && bool(batch.samples()[0].pairs) == (runtime.thread_limit > 1));
    }
    options.calibration_budget_bytes = 1;
    Runtime small(options);
    small.initialize();
    auto small_batch = small.prepare_numeric_batch(small.prepare_numeric(shape), 7);
    check(small_batch.threads() == 1 && !small_batch.samples()[0].pairs);
    options.calibration_budget_bytes = 1 << 20;
    options.prepare_budget_us = 100;
    Runtime timed(options);
    timed.initialize();
    auto slow = timed.prepare_numeric_batch(timed.prepare_numeric(shape), 8, 5ms);
    check(slow.threads() == 1 && !slow.samples()[0].pairs);
}

NumericPlan small_product(const Runtime& runtime) {
    auto op = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    op.m = 2;
    op.k = 1;
    op.axon_only = 1;
    return runtime.prepare_numeric(op);
}

void validation_paths() {
    using detail::BatchPath;
    RuntimeOptions options{.optimization = Optimization::manual, .backend = Parallel::serial};
    Runtime rt(options);
    rt.initialize();
    auto op = small_product(rt);
    std::mt19937 random(5721);
    const float in[]{2, 3}, weight = 2;
    for (unsigned n : {2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 8192}) {
        auto plan = rt.prepare_numeric_batch(op, n);
        check(plan.validation_bytes() == (n > 128 ? n * sizeof(std::uint32_t) : 0));
        std::vector<float> output(n * 3, -1.f);
        std::vector<NumericJob> jobs;
        for (unsigned i = 0; i < n; ++i)
            jobs.push_back({in, 2, &weight, 1, output.data()+2*i, 2});
        auto expect = [&](BatchPath path) {
            const auto preflight = detail::check_numeric_batch(op, jobs, options, nullptr);
            check(preflight.status == AXON_OK && preflight.path == path);
        };
        expect(BatchPath::ordered);
        std::swap(jobs[0], jobs[1]);
        expect(BatchPath::bitmap);
        std::shuffle(jobs.begin(), jobs.end(), random);
        if (jobs.front().output == output.data()) std::swap(jobs.front(), jobs.back());
        expect(BatchPath::bitmap);
        check(rt.run_numeric_batch(plan, jobs).status == AXON_OK);
        for (unsigned i = 0; i < n; ++i) check(output[2*i] == 4 && output[2*i+1] == 6);

        // Each input touches, but does not overlap, a neighboring output.
        std::fill(output.begin(), output.end(), -1.f);
        for (unsigned i = 0; i < n; ++i) {
            output[3*i+2] = 2;
            jobs[i].output = output.data() + 3*i;
            jobs[i].b = output.data() + 3*((i+1)%n)+2;
        }
        std::reverse(jobs.begin(), jobs.end());
        expect(BatchPath::indexed);
        const auto before = output;
        const auto original = jobs.back();
        auto reject = [&](int code) {
            check(rt.run_numeric_batch(plan, jobs).status == code && output == before);
            jobs.back() = original;
        };
        jobs.back().b = output.data()+4;
        reject(AXON_ALIAS);
        jobs.back().a = output.data()+2;
        reject(AXON_ALIAS);
        jobs.back().output = output.data()+2;
        reject(AXON_ALIAS);
        jobs.back().output = reinterpret_cast<float*>(UINTPTR_MAX - 3);
        reject(AXON_OVERFLOW);
        jobs.back().output = &jobs.front();
        reject(AXON_ALIAS);
        check(rt.run_numeric_batch(op, jobs).status == AXON_OK);
        std::copy(before.begin(), before.end(), output.begin());
        check(rt.run_numeric_batch(plan, jobs).status == AXON_OK);
        for (unsigned i = 0; i < n; ++i)
            check(output[3*i] == 4 && output[3*i+1] == 6 && output[3*i+2] == 2);
    }
}

// Independent oracle for overlap checks. Mark individual scalar cells, not
// intervals, including duplicate reads, shuffled writes and partial aliases.
void differential() {
    Runtime rt({.optimization = Optimization::manual, .numeric_only = true});
    rt.initialize();
    auto op = small_product(rt);
    std::mt19937 gen(8675309);
    std::array<float, 128> values;
    for (int t = 0; t < 1000; ++t) {
        std::fill(values.begin(), values.end(), 2.f);
        auto reference = values;
        std::array<bool, 128> written{};
        std::array<NumericJob, 12> jobs;
        bool invalid = false;
        for (unsigned i = 0; i < jobs.size(); ++i) {
            const auto w = t % 3 ? 2*i : gen() % 127;
            const auto a = t % 2 ? 32 + gen() % 95 : gen() % 127;
            const auto b = t % 2 ? 32 + gen() % 96 : gen() % 128;
            invalid |= written[w] || written[w+1];
            written[w] = written[w+1] = true;
            reference[w] = reference[w+1] = 4.f;
            jobs[i] = {&values[a], 2, &values[b], 1, &values[w], 2};
        }
        for (const auto& job : jobs) {
            const auto a = static_cast<const float*>(job.a) - values.data();
            const auto b = static_cast<const float*>(job.b) - values.data();
            invalid |= written[a] || written[a+1] || written[b];
        }
        std::shuffle(jobs.begin(), jobs.end(), gen);
        const auto before = values;
        check(rt.run_numeric_batch(op, jobs).status == (invalid ? AXON_ALIAS : AXON_OK));
        check(values == (invalid ? before : reference));
    }
}

void integer_paths() {
    using detail::BatchPath;
    constexpr std::size_t n = 4097;
    RuntimeOptions options{.optimization = Optimization::manual, .numeric_only = true};
    Runtime rt(options);
    rt.initialize();
    const std::int64_t values[]{-1, 2}, seed[]{7, 8};
    std::vector<std::int64_t> out(3*n, -1);
    const math::I64View view{sizeof(view), 1, values, sizeof(values), 1, 2, 16, 8};
    std::vector<MathJob> jobs;
    for (std::size_t i = 0; i < n; ++i) jobs.push_back({view, seed, 2, out.data()+2*i, 2});
    check(detail::check_math_batch(jobs, options, nullptr).path == BatchPath::ordered);
    std::reverse(jobs.begin(), jobs.end());
    check(detail::check_math_batch(jobs, options, nullptr).path == BatchPath::bitmap);
    check(rt.run_batch(jobs).status == AXON_OK);
    for (std::size_t i = 0; i < n; ++i) check(out[2*i] == 7 && out[2*i+1] == 2);
    for (std::size_t i = 0; i < n; ++i) {
        auto& job = jobs[i];
        job.output = out.data() + 3*(n-1-i);
        if (i % 2) job.input.cols = job.seed_count = job.output_count = 1;
    }
    check(detail::check_math_batch(jobs, options, nullptr).path == BatchPath::indexed);
    std::fill(out.begin(), out.end(), -1);
    const auto before = out;
    jobs.front().seed = out.data()+1;
    check(rt.run_batch(jobs).status == AXON_ALIAS && out == before);
    jobs.front().seed = seed;
    jobs.front().input.data = out.data()+2;
    check(rt.run_batch(jobs).status == AXON_ALIAS && out == before);
    jobs.front().input.data = values;
    check(rt.run_batch(jobs).status == AXON_OK);
    for (std::size_t i = 0; i < n; ++i) {
        check(out[3*i] == 7 && out[3*i+1] == (i % 2 ? -1 : 2) && out[3*i+2] == -1);
    }
}

void workspace_limits() {
    constexpr unsigned n = 513;
    auto budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    RuntimeOptions o{.optimization = Optimization::manual, .managed_budget = budget,
                     .numeric_only = true, .batch_capacity = n, .batch_slots = 2};
    const float a[]{2, 3}, b = 2;
    {
        Runtime rt(o);
        rt.initialize();
        const auto op = small_product(rt);
        const auto reserved = budget->stats().reserved_bytes;
        const auto batch = rt.prepare_numeric_batch(op, n);
        check(batch.validation_bytes() == 2*n*sizeof(std::uint32_t));
        check(reserved >= batch.validation_bytes() && budget->stats().reserved_bytes == reserved);
        try { (void)rt.prepare_numeric_batch(op, n+1); check(false); }
        catch (const std::invalid_argument&) {}
        auto work = [&] {
            std::vector<float> output(3*n, -1);
            std::vector<NumericJob> jobs;
            for (unsigned i = 0; i < n; ++i) jobs.push_back({a,2,&b,1,output.data()+3*i,2});
            jobs.push_back(jobs.back());
            check(rt.run_numeric_batch(op, jobs).status == AXON_POOL_EXHAUSTED);
            jobs.pop_back();
            for (unsigned round = 0; round < 10; ++round) {
                std::rotate(jobs.begin(), jobs.begin()+17, jobs.end());
                std::fill(output.begin(), output.end(), -1.f);
                const auto status = rt.run_numeric_batch(batch, jobs).status;
                check(status == AXON_OK || status == AXON_NUMERIC_BUSY);
                for (unsigned i = 0; i < n; ++i)
                    check(output[3*i] == (status ? -1.f : 4.f) &&
                          output[3*i+1] == (status ? -1.f : 6.f) && output[3*i+2] == -1.f);
            }
        };
        auto copy = batch;
        std::thread other(work);
        work();
        other.join();
        check(copy.validation_bytes() == batch.validation_bytes());
        check(budget->stats().reserved_bytes == reserved);
    }
    check(budget->stats().reserved_bytes == 0);
    o.managed_budget = std::make_shared<memory::MemoryBudget>(256);
    try { Runtime(o).initialize(); check(false); } catch (const std::bad_alloc&) {}
    check(!o.managed_budget->stats().reserved_bytes && o.managed_budget->stats().failures == 1);
    o.batch_slots = 0;
    try { Runtime(o).initialize(); check(false); } catch (const std::invalid_argument&) {}
    o.batch_slots = 33;
    try { Runtime(o).initialize(); check(false); } catch (const std::invalid_argument&) {}
    o.batch_slots = 1;
    o.batch_capacity = SIZE_MAX;
    try { Runtime(o).initialize(); check(false); } catch (const std::invalid_argument&) {}
}
} // namespace

int main() {
    aliases();
    shapes();
    parallel();
    numeric_batches();
    validation_paths();
    differential();
    integer_paths();
    workspace_limits();
    std::cout << "PASS batch preflight, cache, backend selection, idle fallback and lifespan\n";
}
