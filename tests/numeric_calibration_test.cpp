#include "../src/numeric_calibration.hpp"
#include "../src/numeric_panels.hpp"
#include "../src/runtime_detail.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sched.h>
#include <source_location>
#include <sstream>
#include <stdexcept>

namespace {
using namespace axon;
using namespace axon::detail;
using Shape = axon_numeric_options_v1;
using Candidates = NumericCandidates;
namespace fs = std::filesystem;

void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("numeric calibration check at line " + std::to_string(at.line()));
}

struct Temp {
    char path[64] = "/tmp/axon-numeric-XXXXXX";
    Temp() { check(mkdtemp(path)); }
    ~Temp() { std::error_code ec; fs::remove_all(path, ec); }
};

Shape matrix() {
    Shape s{};
    s.op = AXON_NUMERIC_MATMUL;
    s.precision = 32;
    s.m = 8;
    s.n = 7;
    s.k = 9;
    s.lda = 10;
    s.ldb = 11;
    return s;
}

void tuning_costs() {
    TuningCosts cost{100, 40, 1000, 8, 2};
    auto tie = tuning_decision(cost, 20, false, 1);
    check(std::string_view(tie.skipped) == "cost_unprofitable");
    check(tie.estimated_net_ns == 0 && tie.break_even_calls == 21);
    auto accepted = tuning_decision(cost, 21, true, 1);
    check(!accepted.skipped && accepted.estimated_net_ns == 50);
    cost.fixed_ns = 1001;
    check(std::string_view(tuning_decision(cost, 21, false, 1).skipped) == "cost_budget");
    check(!tuning_decision(cost, 21, false, UINT64_MAX).skipped);
    check(tuning_decision(cost, 1, false, 1).estimated_net_ns == -951);
    check(tuning_decision({1, 3, 4}, 2, false, 0).estimated_net_ns == -8);
    check(tuning_decision({2, 1, 0}, 1, false, 0).break_even_calls == 1);
    check(!tuning_decision({2, 1, UINT64_MAX}, UINT64_MAX, false, 0).break_even_calls);
    auto large = tuning_decision({3, 1, UINT64_MAX}, UINT64_MAX / 2 + 1, false, 0);
    check(!large.skipped && large.estimated_net_ns == 1);
    check(tuning_decision({4, UINT64_MAX, 0, 2}, 1, true, 0).skipped);
    check(!tuning_decision({UINT64_MAX, 1, 0}, UINT64_MAX, false, 0).skipped);

    Runtime runtime({.tune_kernels = true, .numeric_only = true});
    runtime.initialize();
    auto s = numeric_options(AXON_NUMERIC_MATMUL, 32, 3);
    s.m = 3;
    s.k = 65;
    auto skipped = runtime.prepare_numeric(s, {}, 20, cost);
    const auto& text = skipped.diagnostics();
    check(skipped.provider() == AXON_NUMERIC_AXON);
    check(text.contains(R"("reason":"cost_unprofitable")"));
    check(text.contains(R"("estimated_net_ns":-1,"break_even_calls":21)"));
    check(text.contains(R"("calibration_peak_bytes":0)") && !text.contains("kernel_trials"));
    check(runtime.prepare_numeric(s, {}, 0, cost).diagnostics().contains("cost_unknown"));
    check(runtime.prepare_numeric(s, {}, 21, cost).diagnostics().contains(R"("tuning_decision":"eligible")"));
    try {
        (void)runtime.prepare_numeric(s, {}, 30, TuningCosts{10, 0, 1});
        check(false);
    } catch (const NumericError& e) { check(e.status == AXON_BAD_LAYOUT); }
    s.provider = AXON_NUMERIC_AXON;
    check(!runtime.prepare_numeric(s, {}, 20, cost).diagnostics().contains("tuning_decision"));
    s.provider = AXON_NUMERIC_AUTO;
    s.m = 0;
    try {
        (void)runtime.prepare_numeric(s, {}, 20, cost);
        check(false);
    } catch (const NumericError& e) { check(e.status == AXON_BAD_LAYOUT); }
}

void budgets() {
    RuntimeOptions o;
    RuntimePlan p;
    auto s = matrix();
    const auto bytes = 4u * (79 + 95 + 2 * 8 * 7);
    check(numeric_calibration_bytes(s) == bytes);
    check(numeric_calibration_bytes(s, {4,12,28}) == 1180);
    check(numeric_calibration_bytes(s, {4,16,65}) == SIZE_MAX);
    check(numeric_calibration_bytes(s, {4,2,8}) == SIZE_MAX);
    o.calibration_budget_bytes = bytes;
    check(fits_numeric_budget(o, p, s));
    p.hardware.memory_limit = bytes - 1;
    check(!fits_numeric_budget(o, p, s));
    p.hardware.memory_limit.reset();
    p.hardware.physical_memory = bytes - 1;
    check(!fits_numeric_budget(o, p, s));
    p.hardware.physical_memory = 0;
    o.calibration_budget_bytes = bytes - 1;
    check(!fits_numeric_budget(o, p, s));
    s.m = s.n = s.k = s.lda = s.ldb = 256;
    check(numeric_calibration_bytes(s) == 1024 * 1024);
    s.m = UINT64_MAX;
    check(numeric_calibration_bytes(s) == SIZE_MAX);
    s = {};
    s.precision = 64;
    s.op = AXON_NUMERIC_FFT;
    s.n = 64;
    check(numeric_calibration_bytes(s) == 8 * 7 * 64);
    s.inplace = 1;
    check(numeric_calibration_bytes(s) == 8 * 5 * 64);
    check(numeric_calibration_bytes(s, {8,64,64}) == 8 * 5 * 64 + 8);
    check(numeric_calibration_bytes(s, {8,64,16}) == SIZE_MAX);
    check(numeric_calibration_bytes(s, {8,0,8}) == SIZE_MAX);
    s.inplace = 0;
    s.op = AXON_NUMERIC_IRFFT;
    check(numeric_calibration_bytes(s) == 8 * (66 + 3 * 64));
    s.n = UINT64_MAX;
    check(numeric_calibration_bytes(s) == SIZE_MAX);
}

// A restricted plan can still tune AXON kernels. A trial prepared on a
// different CPU must never populate the initializing thread's cache key.
void moved_cpu() {
    cpu_set_t original;
    if (sched_getaffinity(0, sizeof(original), &original) || CPU_COUNT(&original) < 2) return;
    const auto cpus = hardware::detect().cpus;
    auto pin = [](int id) {
        cpu_set_t single;
        CPU_ZERO(&single);
        CPU_SET(id, &single);
        return !sched_setaffinity(0, sizeof(single), &single);
    };
    if (!pin(cpus[0])) return;
    struct Restore {
        const cpu_set_t& mask;
        ~Restore() { sched_setaffinity(0, sizeof(mask), &mask); }
    } restore{original};
    for (bool required : {false, true}) {
        Temp directory;
        RuntimeOptions o{.memory_budget=1024, .cache_directory=directory.path,
                         .pool_policy=required ? PoolPolicy::required : PoolPolicy::automatic,
                         .backend=Parallel::serial, .tune_kernels=true};
        Runtime runtime(o);
        runtime.initialize();
        if (!pin(cpus[1])) return;
        auto shape = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
        shape.m = 64;
        shape.k = 256;
        shape.axon_only = !required;
        auto trial = runtime.prepare_numeric(shape);
        if (trial.diagnostics().contains("single_kernel")) return;
        check(trial.diagnostics().contains("\"kernel_cache\":\"written\""));
        check(runtime.prepare_numeric(shape).diagnostics().contains("\"kernel_cache\":\"hit\""));
        check(pin(cpus[0]));
        check(runtime.prepare_numeric(shape).diagnostics().contains("\"kernel_cache\":\"written\""));
    }
}

struct MatrixRunner {
    enum Behavior { valid, incorrect, fail, mutate, late_failure } behavior{};
    unsigned calls{};
    NumericAlignment observed{};
    static int run(void* ctx, bool validate, const void* a, const void* b, void* out) noexcept {
        auto& self = *static_cast<MatrixRunner*>(ctx);
        auto mod = [](const void* p) { return unsigned(reinterpret_cast<std::uintptr_t>(p) % 64); };
        self.observed = {mod(a), mod(b), mod(out)};
        self.calls++;
        if (self.behavior == fail || (!validate && self.behavior == late_failure)) return AXON_INTERNAL;
        auto* result = static_cast<float*>(out);
        const auto rc = axon_math_matmul_f32_v1(8, 7, 9, static_cast<const float*>(a), 79, 10,
            static_cast<const float*>(b), 95, 11, result, 56, AXON_MATH_KERNEL_AUTO);
        if (self.behavior == incorrect) result[55] = std::numeric_limits<float>::quiet_NaN();
        if (self.behavior == mutate) static_cast<float*>(const_cast<void*>(a))[0] += 1;
        return rc;
    }
};

void aligned_trials() {
    Temp directory;
    RuntimeOptions options{.cache_directory=directory.path, .calibration_budget_bytes=1180};
    RuntimePlan p;
    p.hardware = hardware::detect();
    MatrixRunner runner;
    Candidates c{};
    c[1] = {&runner, MatrixRunner::run, "axon"};
    c[internal_kernel] = {&runner, MatrixRunner::run, "baseline"};
    NumericAlignment positions{4,12,28};
    auto tune = [&] { return calibrate_numeric(options, p, matrix(), c, positions); };
    auto initial = tune();
    check(initial.cache == CacheStatus::written && initial.peak_bytes == 1180);
    check(runner.observed.a == 4 && runner.observed.b == 12 && runner.observed.out == 28);
    check(initial.compute[internal_kernel].pairs == 20 && !initial.compute[AXON_NUMERIC_OPENBLAS].pairs);
    runner.calls = 0;
    check(tune().cache == CacheStatus::hit && !runner.calls);
    // A smaller scratch allowance can replay the very same measurements.
    // It cannot authorize a new trial, a different binary, or a profile change.
    options.calibration_budget_bytes = 0;
    auto replay = tune();
    check(replay.cache == CacheStatus::hit && !replay.peak_bytes && !runner.calls);
    c[internal_kernel].fingerprint = "replaced";
    check(tune().skipped == "calibration_budget" && !runner.calls);
    c[internal_kernel].fingerprint = "baseline";
    options.retune = true;
    check(tune().skipped == "calibration_budget" && !runner.calls);
    options.retune = false;
    options.profile = Profile::throughput;
    check(tune().skipped == "calibration_budget" && !runner.calls);
    options.profile = Profile::balanced;
    options.calibration_budget_bytes = 1180;
    options.cache_only = true;
    positions.a = 0;
    check(tune().skipped == "cache_miss" && !runner.calls);
    options.cache_only = false;
    options.calibration_budget_bytes = 1179;
    check(tune().reasons[internal_kernel] == "calibration_budget" && !runner.calls);
    options.calibration_budget_bytes = 1180;
    // Simulate a mask change after the preparing thread sampled its environment.
    p.hardware.cpus.push_back(-1);
    auto changed = tune();
    check(changed.cache == CacheStatus::unavailable && changed.skipped == "hardware_changed");
    options.cache_only = true;
    check(tune().skipped == "cache_miss");
}

// The calibration allowance is deliberately excluded from the numeric key.
// If it shrinks after measuring a live-packed challenger, re-use the exact
// samples for the remaining scratch-free challengers without re-running trials.
void narrowed_kernel_replay() {
    Temp directory;
    RuntimeOptions options{.cache_directory = directory.path};
    RuntimePlan p;
    p.hardware = hardware::detect();
    MatrixRunner runner;
    Candidates c{};
    c[AXON_NUMERIC_AXON] = {&runner, MatrixRunner::run, "axon"};
    c[internal_kernel] = {&runner, MatrixRunner::run, "direct"};
    c[internal_kernel + 1] = {&runner, MatrixRunner::run, "packed", 256};
    auto tune = [&] { return calibrate_numeric(options, p, matrix(), c); };
    const auto measured = tune();
    check(measured.cache == CacheStatus::written);
    check(measured.compute[internal_kernel].pairs == 20);
    check(measured.compute[internal_kernel + 1].pairs == 20);
    runner.calls = 0;
    check(tune().cache == CacheStatus::hit && !runner.calls);
    c[internal_kernel + 1] = {};
    options.cache_only = true;
    options.calibration_budget_bytes = 0;
    const auto replay = tune();
    check(replay.cache == CacheStatus::hit && !replay.peak_bytes && !runner.calls);
    check(replay.compute[internal_kernel] == measured.compute[internal_kernel]);
    check(replay.dispatch[internal_kernel] == measured.dispatch[internal_kernel]);
    check(replay.selected != internal_kernel + 1 && !replay.compute[internal_kernel + 1].pairs);
    c[internal_kernel].fingerprint += "-updated";
    check(tune().skipped == "calibration_budget" && !runner.calls);
    c[internal_kernel].fingerprint = "direct";
    check(calibrate_numeric(options, p, matrix(), c, {4, 0, 4}).skipped == "calibration_budget");
    check(!runner.calls);
    c[internal_kernel + 2] = {&runner, MatrixRunner::run, "other_direct"};
    check(tune().skipped == "calibration_budget" && !runner.calls);
    c[internal_kernel + 2] = {};

    // The reduced entry has its own exact key and checksum. A corrupt
    // entry, prior schema or absent reduced entry must not borrow the full
    // record implicitly (including one trained before subset support).
    fs::path reduced_path;
    std::string reduced_record;
    for (const auto& entry : fs::directory_iterator(directory.path)) {
        std::ifstream in(entry.path());
        std::ostringstream body;
        body << in.rdbuf();
        auto text = body.str();
        const auto packed = std::to_string(internal_kernel + 1) + "=" +
                            std::to_string(cache::checksum("packed"));
        if (text.find(packed) != std::string::npos) continue;
        check(reduced_path.empty());
        reduced_path = entry.path();
        reduced_record = std::move(text);
    }
    check(!reduced_path.empty() && reduced_record.starts_with("AXON-numeric/4 "));
    std::ofstream(reduced_path) << "corrupt";
    check(tune().skipped == "calibration_budget" && !runner.calls);
    auto stale = reduced_record;
    stale[std::string_view("AXON-numeric/").size()] = '3';
    stale.resize(stale.rfind('\n', stale.size() - 2) + 1);
    stale += std::to_string(cache::checksum(stale)) + '\n';
    std::ofstream(reduced_path) << stale;
    check(tune().skipped == "calibration_budget" && !runner.calls);
    std::ofstream(reduced_path) << reduced_record;
    check(tune().cache == CacheStatus::hit && !runner.calls);
    check(fs::remove(reduced_path));
    check(tune().skipped == "calibration_budget" && !runner.calls);
    c[internal_kernel + 1] = {&runner, MatrixRunner::run, "packed", 256};
    options.calibration_budget_bytes = 4096;
    check(tune().cache == CacheStatus::hit && !runner.calls);

    // Failure of any measured candidate cannot mint a reusable subset.
    Temp failed;
    options.cache_directory = failed.path;
    options.cache_only = false;
    options.calibration_budget_bytes = 4096;
    MatrixRunner bad{MatrixRunner::incorrect};
    c[internal_kernel + 1] = {&bad, MatrixRunner::run, "packed", 256};
    check(tune().cache != CacheStatus::written);
    c[internal_kernel + 1] = {};
    options.cache_only = true;
    options.calibration_budget_bytes = 0;
    runner.calls = 0;
    check(tune().cache != CacheStatus::hit && !runner.calls);
}

void rejection() {
    MatrixRunner axon, bad, good;
    Candidates c{};
    c[1] = {&axon, MatrixRunner::run, "axon"};
    c[2] = {&bad, MatrixRunner::run, "bad"};
    c[3] = {&good, MatrixRunner::run, "good"};
    using enum MatrixRunner::Behavior;
    for (auto [behavior, reason] : {std::pair{incorrect, "incorrect_result"},
             {fail, "execution_failed"}, {mutate, "input_changed"}, {late_failure, "execution_failed"}}) {
        bad.behavior = behavior;
        auto result = calibrate_numeric({}, {}, matrix(), c);
        check(result.selected != 2 && result.reasons[2] == reason);
        check(result.compute[3].pairs == 20 && result.peak_bytes == numeric_calibration_bytes(matrix()));
    }
    for (auto behavior : {incorrect, fail, mutate, late_failure}) {
        axon.behavior = behavior;
        try {
            calibrate_numeric({}, {}, matrix(), c);
            check(false);
        } catch (const NumericError& e) {
            check(e.status == AXON_INTERNAL);
        }
    }
    axon.calls = 0;
    check(calibrate_numeric({.calibration_budget_bytes = 0}, {}, matrix(), c).selected == 1);
    check(!axon.calls);
}

// Use deterministic synthetic timings only for decision tests. Files hold
// measurements, and selection must be recomputed on every cache hit.
void cached(Profile profile = Profile::balanced) {
    Temp directory;
    RuntimeOptions o{.profile = profile, .cache_directory = directory.path};
    RuntimePlan p;
    MatrixRunner runner;
    Candidates c{};
    c[1] = {&runner, MatrixRunner::run, "axon"};
    c[2] = {&runner, MatrixRunner::run, "OpenBLAS-1", 1024};
    c[3] = {&runner, MatrixRunner::run, "oneMKL-1", 512};
    auto tune = [&] { return calibrate_numeric(o, p, matrix(), c); };
    auto initial = tune();
    check(initial.cache == CacheStatus::written && initial.compute[2].pairs == 20);
    runner.calls = 0;
    auto hit = tune();
    check(hit.cache == CacheStatus::hit && hit.selected == initial.selected && !runner.calls);
    check(hit.compute == initial.compute && hit.dispatch == initial.dispatch);
    auto path = fs::directory_iterator(directory.path)->path();
    std::ifstream in(path);
    std::string line1, line2;
    check(bool(std::getline(in, line1) && std::getline(in, line2)));
    benchmark::Samples win{100, 110, 95, 110, 12, 20};
    auto fixture = [&](benchmark::Samples first, benchmark::Samples second) {
        std::ostringstream out;
        out << line1 << '\n' << line2 << '\n';
        for (auto sample : {win, first, win, second}) cache::write_sample(out, sample);
        const auto digest = cache::checksum(out.view());
        std::ofstream(path) << out.str() << digest << '\n';
        return tune();
    };
    if (profile == Profile::throughput || profile == Profile::embedded) {
        auto tail = win;
        tail.candidate_p95_ns = 121;
        auto decision = fixture(tail, tail);
        check(decision.cache == CacheStatus::hit);
        check(decision.selected == (profile == Profile::throughput ? 3u : 1u));
        ++tail.candidate_p95_ns;
        check(fixture(tail, tail).selected == 1);
        return;
    }
    check(fixture(win, win).selected == 3);  // equal timings, lower memory
    c[3].fingerprint_ns = 1000;
    remember_providers(o, p, matrix(), c, tune());
    auto hint = [&] { return cached_providers(o, p, matrix(), c[1]); };
    check(hint().mask == 3 && !hint().retain_axon);
    o.cache_only = true;
    o.expected_calls = 25;
    c[2].prepare_ns = c[3].prepare_ns = 126;
    check(fixture(win, win).selected == 1);
    check(hint().mask == 1 && hint().cost_mask == 2);
    check(cached_providers(o, p, matrix(), c[1], {}, false).mask == 3);
    auto pair = c;
    pair[3] = {};
    pair[2].prepare_ns = 0;
    const auto alone = calibrate_numeric(o, p, matrix(), pair);
    check(alone.cache == CacheStatus::hit && alone.selected == 2);
    pair[2].fingerprint += "-updated";
    check(calibrate_numeric(o, p, matrix(), pair).skipped == "cache_miss");
    o.expected_calls = 101;
    check(hint().mask == 3);
    o.expected_calls = 26;
    check(fixture(win, win).selected == 3);
    o.expected_calls = 0;
    o.cache_only = false;
    auto better = win;
    --better.candidate_median_ns;
    check(fixture(better, win).selected == 2);
    auto tail = win;
    ++tail.candidate_p95_ns;
    auto wins = win;
    --wins.wins;
    auto refused = fixture(tail, wins);
    check(refused.cache == CacheStatus::hit && refused.selected == 1);
    check(refused.reasons[2] == "dispatch_threshold" && refused.reasons[3] == "dispatch_threshold");
    check(!hint().mask && hint().retain_axon);
    check(!cached_providers(o, p, matrix(), c[1], {4, 0, 0}).mask);
    wins.wins = 21;
    check(fixture(wins, win).cache == CacheStatus::written);
    std::ofstream(path) << "corrupt";
    check(!hint().mask && !hint().retain_axon);
    check(tune().cache == CacheStatus::written);
    c[3].fingerprint += "-new";
    check(tune().cache == CacheStatus::written);
    check(tune().cache == CacheStatus::hit);
    p.hardware.cpu_quota = 1;
    check(tune().cache == CacheStatus::written);
    o.retune = true;
    check(tune().cache == CacheStatus::written);
    c[2].fingerprint.clear();
    check(tune().cache == CacheStatus::disabled);
}

struct Transform {
    Shape s{};
    std::array<double, 64> table{};
    static int run(void* ctx, bool, const void* a, const void* b, void* out) noexcept {
        const auto& [s, table] = *static_cast<Transform*>(ctx);
        const auto n = s.n, bins = 2 * (n / 2 + 1);
        if (b || (a == out) != bool(s.inplace)) return AXON_BAD_LAYOUT;
        const auto* input = static_cast<const double*>(a);
        auto* output = static_cast<double*>(out);
        if (s.op >= AXON_NUMERIC_RFFT) {
            const bool inverse = s.op == AXON_NUMERIC_IRFFT;
            return axon_math_rfft_f64_v1(n, table.data(), n, input, inverse ? bins : n,
                output, inverse ? n : bins, inverse, AXON_MATH_KERNEL_AUTO);
        }
        if (!s.inplace) std::copy_n(input, 2 * n, output);
        return axon_math_fft_f64_v1(n, table.data(), n, output, 2 * n,
                                    s.op == AXON_NUMERIC_IFFT, AXON_MATH_KERNEL_AUTO);
    }
};

void scalar_plans() {
    Temp directory;
    // Three FP32 columns keep AUTO on the baseline on every SIMD target.
    auto s = numeric_options(AXON_NUMERIC_MATMUL, 32, 3);
    s.m = 3;
    s.k = 65;
    s.axon_only = true;
    RuntimeOptions options{.profile = Profile::embedded, .cache_directory = directory.path,
                           .backend = Parallel::serial, .numeric_only = true};
    auto prepare = [&] {
        Runtime runtime(options);
        runtime.initialize();
        return runtime.prepare_numeric(s);
    };
    auto baseline = prepare();
    auto unchanged = [](const NumericPlan& p) {
        check(std::string_view(p.kernel_name()) == "baseline");
        check(p.diagnostics().contains(R"("kernel":"baseline")"));
    };
    unchanged(baseline);
    check(!baseline.diagnostics().contains("kernel_trials"));
    options.tune_kernels = true;
    options.cache_only = true;
    auto miss = prepare();
    unchanged(miss);
    check(miss.diagnostics().contains(R"("kernel_comparison":"cache_miss")"));
    options.cache_only = false;
    options.expected_calls = 5;
    auto short_run = prepare();
    unchanged(short_run);
    check(short_run.diagnostics().contains("short_lifetime"));
    options.expected_calls = 0;
    options.prepare_budget_us = 1;
    auto timed_out = prepare();
    unchanged(timed_out);
    check(timed_out.diagnostics().contains(R"("kernel_comparison":"time_budget")"));
    options.prepare_budget_us = 0;
    auto measured = prepare();
    check(measured.diagnostics().contains(R"("kernel_cache":"written")"));
    Runtime cached(options);
    cached.initialize();
    auto gated = cached.prepare_numeric(s, {}, 50, TuningCosts{10, 20, 0});
    check(gated.diagnostics().contains(R"("kernel_cache":"hit")"));
    check(gated.diagnostics().contains(R"("calibration_peak_bytes":0)"));
    check(measured.diagnostics().contains("scalar_hoist") && measured.diagnostics().contains("scalar_2x2"));
    check(measured.diagnostics().contains(std::string("\"kernel\":\"") + measured.kernel_name() + "\""));
    options.cache_only = true;
    options.calibration_budget_bytes = 0;
    auto replay = prepare();
    check(replay.diagnostics().contains(R"("kernel_cache":"hit")"));
    check(std::string_view(replay.kernel_name()) == measured.kernel_name());
    std::array<float, 195> a, b;
    a.fill(1);
    b.fill(2);
    std::array<float, 9> out{};
    check(replay.execute(a.data(), a.size(), b.data(), b.size(), out.data(), out.size()) == AXON_OK);
    check(std::ranges::all_of(out, [](float v) { return v == 130; }));
    s.kernel = AXON_MATH_KERNEL_BASELINE;
    auto forced = prepare();
    unchanged(forced);
    check(!forced.diagnostics().contains("kernel_trials"));
    s.kernel = AXON_MATH_KERNEL_AUTO;
    s.provider = AXON_NUMERIC_AXON;
    auto explicit_axon = prepare();
    unchanged(explicit_axon);
    check(!explicit_axon.diagnostics().contains("kernel_trials"));
}

void wide_plans() {
    Temp directory;
    RuntimeOptions options{.cache_directory = directory.path, .backend = Parallel::serial,
                           .numeric_only = true};
    auto s = numeric_options(AXON_NUMERIC_MATMUL, 32, 32);
    s.m = s.lda = s.ldb = s.k = 32;
    s.axon_only = true;
    auto prepare = [&] {
        Runtime runtime(options);
        runtime.initialize();
        return runtime.prepare_numeric(s);
    };
    const char* why = nullptr;
    const auto wide = avx512_kernel(s, 4, &why);
    const auto control = prepare();
    check(control.diagnostics().contains(R"("avx512_candidates":"not_requested")"));
    check(!control.diagnostics().contains("avx512_4_fma"));
    check(std::string_view(control.kernel_name()) == bind_numeric_kernel(s).name);
    options.tune_kernels = true;
    auto measured = prepare();
    check(measured.diagnostics().contains(std::string(R"("avx512_candidates":")") + why + '"'));
    for (const char* name : {"avx512_4_fma", "avx512_6_fma", "avx512_8_fma"})
        check(measured.diagnostics().contains(std::string("\"") + name + "\":{") == bool(wide.run));
    check(measured.diagnostics().contains(R"("kernel_cache":"written")"));
    options.cache_only = true;
    options.calibration_budget_bytes = 0;
    auto replay = prepare();
    check(replay.diagnostics().contains(R"("kernel_cache":"hit")"));
    check(std::string_view(measured.kernel_name()) == replay.kernel_name());
    std::array<float, 32 * 32> a{}, b{}, out{};
    a.fill(2);
    b.fill(-3);
    check(replay.execute(a.data(), a.size(), b.data(), b.size(), out.data(), out.size()) == AXON_OK);
    check(std::ranges::all_of(out, [](float v) { return v == -192; }));
    s.kernel = AXON_MATH_KERNEL_BASELINE;
    auto forced = prepare();
    check(std::string_view(forced.kernel_name()) == "baseline");
    check(!forced.diagnostics().contains("kernel_trials"));
}

void runtime_narrowed_replay() {
    Temp directory;
    RuntimeOptions options{.cache_directory = directory.path, .calibration_budget_bytes = 65536,
                           .backend = Parallel::serial, .tune_kernels = true, .numeric_only = true};
    auto s = numeric_options(AXON_NUMERIC_MATMUL, 32, 32);
    s.m = s.k = s.lda = s.ldb = s.n;
    if (!panel_kernel(s, 4, PanelMode::live).run) return;
    auto prepare = [&] {
        Runtime runtime(options);
        runtime.initialize();
        return runtime.prepare_numeric(s);
    };
    const auto measured = prepare();
    check(measured.diagnostics().contains(R"("kernel_cache":"written")"));
    check(measured.diagnostics().contains(R"("packed_b":{)"));
    options.cache_only = true;
    options.calibration_budget_bytes = 0;
    const auto replay = prepare();
    check(replay.diagnostics().contains(R"("kernel_cache":"hit")"));
    check(replay.diagnostics().contains(R"("calibration_peak_bytes":0)"));
    check(!replay.diagnostics().contains(R"("packed_b":{)"));
    check(!replay.requirements().execution_scratch_bytes);
    std::array<float, 32 * 32> a{}, b{}, out{};
    a.fill(2);
    b.fill(-3);
    check(replay.execute(a.data(), a.size(), b.data(), b.size(), out.data(), out.size()) == AXON_OK);
    check(std::ranges::all_of(out, [](float v) { return v == -192; }));
}

void transforms() {
    Transform fixture;
    auto& s = fixture.s;
    s.precision = 64;
    Candidates c{};
    c[1] = {&fixture, Transform::run, "axon"};
    c[3] = {&fixture, Transform::run, "vendor"};
    for (auto n : {1u, 2u, 64u}) {
        s.n = n;
        check(axon_math_fft_prepare_f64_v1(n, fixture.table.data(), n) == AXON_OK);
        for (auto op : {AXON_NUMERIC_FFT, AXON_NUMERIC_IFFT, AXON_NUMERIC_RFFT, AXON_NUMERIC_IRFFT}) {
            s.op = op;
            for (s.inplace = 0; s.inplace <= static_cast<unsigned>(op < AXON_NUMERIC_RFFT); ++s.inplace) {
                auto result = calibrate_numeric({}, {}, s, c);
                check(result.compute[3].pairs == 20 && result.reasons[2].empty());
            }
        }
    }
}
}  // namespace

int main() {
    tuning_costs();
    budgets();
    moved_cpu();
    aligned_trials();
    narrowed_kernel_replay();
    rejection();
    cached();
    cached(Profile::embedded);
    cached(Profile::throughput);
    scalar_plans();
    wide_plans();
    runtime_narrowed_replay();
    transforms();
}
