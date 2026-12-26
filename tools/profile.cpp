#include <axon/runtime.hpp>
#include "../src/numeric_parse.hpp"
#ifndef AXON_NO_BULK
#include <axon/net/runtime_config.hpp>
#endif

#include <charconv>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>

namespace {
using namespace axon;

template<class T = std::size_t>
T number(std::string_view arg, bool allow_zero = false) {
    T n{};
    const auto end = arg.data() + arg.size();
    auto [ptr, ec] = std::from_chars(arg.data(), end, n);
    if (ec != std::errc{} || ptr != end || (!n && !allow_zero))
        throw std::invalid_argument("invalid integer argument");
    return n;
}

NumericOptions numeric(std::string_view text) {
    auto next = [&] {
        const auto pos = text.find(',');
        if (pos == text.npos) throw std::invalid_argument("missing --numeric field");
        auto value = text.substr(0, pos);
        text.remove_prefix(pos + 1);
        return value;
    };
    const auto op = detail::numeric_operation(next());
    auto o = numeric_options(op, detail::numeric_precision(next()), 0);
    o.provider = detail::numeric_provider(next());
    if (o.op == AXON_NUMERIC_MATMUL) {
        o.m = number(next());
        o.n = number(next());
        if (text.find(',') == text.npos) o.k = number(text);
        else {
            o.k = number(next());
            o.lda = number(next());
            o.ldb = number(text);
        }
    } else if (text.find(',') == text.npos) o.n = number(text);
    else {
        o.n = number(next());
        o.inplace = number<unsigned>(text, true);
    }
    return o;
}

MathShape shape(std::string_view text) {
    auto field = [&] {
        const auto end = text.find(',');
        if (end == text.npos) throw std::invalid_argument("expected six fields in --shape");
        const auto part = text.substr(0, end);
        text.remove_prefix(end + 1);
        return part;
    };
    MathShape s{number<std::uint64_t>(field()), number<std::uint64_t>(field()),
                number<std::uint64_t>(field()), number<std::uint64_t>(field()),
                number<std::uint32_t>(field(), true), number<std::uint32_t>(text)};
    constexpr auto width = sizeof(std::int64_t);
    if (s.seeded > 1 || s.row_stride_bytes % width || s.col_stride_bytes % width ||
        (s.row_stride_bytes - width) / s.col_stride_bytes < s.cols - 1)
        throw std::invalid_argument("invalid --shape stride or seed flag");
    return s;
}

void show(std::string_view label, const benchmark::Samples& s) {
    if (s.pairs)
        std::cout << label << " base_ns=" << s.base_median_ns << " base_p95_ns=" << s.base_p95_ns
                  << " candidate_ns=" << s.candidate_median_ns
                  << " candidate_p95_ns=" << s.candidate_p95_ns
                  << " wins=" << s.wins << "/" << s.pairs << " ties=" << s.ties << '\n';
}

std::string kernels(std::uint32_t bits) {
    std::string names;
    if (bits & AXON_MATH_KERNEL_BASELINE) names = "baseline";
    if (bits & AXON_MATH_KERNEL_AVX2) names += ",avx2";
    if (bits & AXON_MATH_KERNEL_NEON) names += ",neon";
    if (bits & AXON_MATH_KERNEL_MASK) names += ",mask";
    return names;
}

void show_rss() {
    rusage usage{};
    std::cout << "peak_rss_bytes=";
    // Linux reports the process high-water mark in KiB.
    if (getrusage(RUSAGE_SELF, &usage) == 0 && usage.ru_maxrss > 0)
        std::cout << static_cast<std::uint64_t>(usage.ru_maxrss) * 1024;
    else std::cout << "unknown";
    std::cout << '\n';
}

void show_shape(std::size_t index, const ShapePlan& plan, const RuntimeOptions& options) {
    const auto& s = plan.shape;
    const auto reason = !plan.skipped ? "none" :
        options.optimization == Optimization::manual ? "manual" :
        !options.calibration_budget_bytes ? "disabled" :
        plan.workspace_bytes > options.calibration_budget_bytes ? "calibration_budget" : "memory_limit";
    std::cout << "shape=" << index << " rows=" << s.rows << " cols=" << s.cols
              << " row_stride_bytes=" << s.row_stride_bytes << " col_stride_bytes=" << s.col_stride_bytes
              << " seeded=" << s.seeded << " batch=" << s.batch
              << " path=" << math::path(plan.kernel, s.col_stride_bytes)
              << " candidate=" << math::path(plan.candidate, s.col_stride_bytes)
              << " threads=" << plan.threads << " workspace_bytes=" << plan.workspace_bytes
              << " skipped=" << plan.skipped << " skip_reason=" << reason << '\n';
    for (std::size_t i = 0; i < plan.distributions.size(); ++i) {
        if (plan.distributions[i].pairs)
            show("distribution shape=" + std::to_string(index) +
                 " positive_percent=" + std::to_string(positive_percent[i]), plan.distributions[i]);
    }
    for (std::size_t i = 0; i < plan.parallel.size(); ++i) {
        if (plan.parallel[i].pairs)
            show("parallel shape=" + std::to_string(index) +
                 " threads=" + std::to_string(2u << i), plan.parallel[i]);
        if (plan.dispatch[i].pairs)
            show("dispatch shape=" + std::to_string(index) +
                 " threads=" + std::to_string(2u << i), plan.dispatch[i]);
    }
}

void inspect(const hardware::Profile& h) {
    std::cout << "arch=" << h.arch << " model=" << (h.model.empty() ? "unknown" : h.model)
              << " hypervisor_flag=" << h.hypervisor << "\nallowed_cpus=";
    for (auto id : h.cpus) std::cout << (id == h.cpus.front() ? "" : ",") << id;
    std::cout << " worker_ceiling=" << h.worker_limit()
              << " cpu_quota=" << (h.cpu_quota ? std::to_string(*h.cpu_quota) : "unknown_or_max")
              << "\nphysical_bytes=" << h.physical_memory
              << " memory_limit=" << (h.memory_limit ? std::to_string(*h.memory_limit) : "unknown_or_max")
              << "\nline_bytes=" << h.line_bytes << " l1d_bytes=" << h.l1d_bytes
              << " l2_bytes=" << h.l2_bytes << " l3_bytes=" << h.l3_bytes
              << "\navx2=" << h.avx2 << " fma=" << h.fma << " bmi1=" << h.bmi1 << " bmi2=" << h.bmi2 << " avx512f=" << h.avx512f
              << " neon=" << h.neon << " sve=" << h.sve << " sve2=" << h.sve2 << '\n';
    std::cout << "preempt_rt=" << (h.realtime_kernel ? (*h.realtime_kernel ? "yes" : "no") : "unknown")
              << " numa_nodes=" << h.numa_nodes.size() << '\n';
    for (const auto& node : h.numa_nodes) {
        std::cout << "numa_node=" << node.id << " cpus=";
        for (int id : node.cpus) std::cout << (id == node.cpus.front() ? "" : ",") << id;
        std::cout << '\n';
    }
    // Resolve the shared-library symbol, avoiding a possible caller-side PLT address.
    Dl_info info{};
    const auto symbol = dlsym(RTLD_DEFAULT, "axon_math_fill_forward_positive_i64_v1");
    const auto file = symbol && dladdr(symbol, &info) && info.dli_fname ? info.dli_fname : "unknown";
    std::cout << "math_library=" << file << "\nbuild_id=" << axon_math_build_id_v1()
              << " math_abi=1 compiled=" << kernels(axon_math_kernels_v1(0))
              << " available=" << kernels(axon_math_kernels_v1(1))
              << " c_path_8=" << axon_math_path_v1(8)
              << " c_path_40=" << axon_math_path_v1(40) << '\n';
    std::cout << "matmul_64x64x64_f32=" << axon_math_matmul_path_f32_v1(64, 64, 64, AXON_MATH_KERNEL_AUTO)
              << " matmul_64x64x64_f64=" << axon_math_matmul_path_f64_v1(64, 64, 64, AXON_MATH_KERNEL_AUTO)
              << " gemv_256x256_f32=" << axon_math_matmul_path_f32_v2(256, 1, 256, 256, 1, 0)
              << " fft_1024_f32=" << axon_math_fft_path_f32_v1(1024, AXON_MATH_KERNEL_AUTO)
              << " fft_1024_f64=" << axon_math_fft_path_f64_v1(1024, AXON_MATH_KERNEL_AUTO)
              << " rfft_1024_f32=" << axon_math_rfft_path_f32_v1(1024, AXON_MATH_KERNEL_AUTO)
              << " rfft_1024_f64=" << axon_math_rfft_path_f64_v1(1024, AXON_MATH_KERNEL_AUTO) << '\n';
}
}  // namespace

int main(int argc, char** argv) try {
    RuntimeOptions o;
    std::uint32_t vendor_threads = 0;
    bool inspect_only = false;
    bool explicit_shapes = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        auto next = [&]() -> std::string_view {
            if (++i >= argc) throw std::invalid_argument("missing argument");
            return argv[i];
        };
        if (arg == "--help") {
            std::cout << "axon_profile [--inspect] [--cache-dir DIR] [--retune] [--columns N]\n"
                         "  [--frame-bytes N] [--simultaneous N] [--memory-budget BYTES]\n"
                         "  [--pool-policy auto|required] [--calibration-budget-bytes N]\n"
                         "  [--managed-budget-bytes N] [--cache-only] [--tune-kernels]\n"
                         "  [--expected-calls N] [--prepare-budget-us N] [--mixed-fft N]\n"
                         "  [--cpu ID (repeatable)] [--numa-node ID] [--lock-frame-pool]\n"
                         "  [--backend auto|serial|tbb] [--max-threads auto|N]\n"
                         "  [--vendor-threads N] (explicit oneMKL matmul shapes only)\n"
                         "  [--numeric matmul,f32|f64,PROVIDER,M,N,K[,LDA,LDB]]\n"
                         "  [--numeric fft|ifft|rfft|irfft,f32|f64,PROVIDER,N[,INPLACE]]\n"
                         "    PROVIDER is auto, axon, openblas (matmul only), or onemkl.\n"
                         "  [--shape ROWS,COLS,ROW_STRIDE_BYTES,COL_STRIDE_BYTES,SEED_FLAG,BATCH]\n"
                         "    Repeat for up to 8 shapes. First --shape replaces configured shapes.\n"
                         "    SEED_FLAG is 0 or 1. One batch contains BATCH independent matrices.\n"
                         "  [--local-frame-pool] [--profile balanced|embedded|latency|throughput]\n"
#ifndef AXON_NO_BULK
                         "  [--config FILE (first option)]\n"
#endif
#if !defined(AXON_NO_BULK) || defined(AXON_LOCAL_RUNTIME)
                         "  [--thread] [--tune-affinity] [--tune-requests]\n"
#endif
                ;
            return 0;
        } else if (arg == "--inspect") inspect_only = true;
        else if (arg == "--numa-node") o.numa_node = number<int>(next(), true);
        else if (arg == "--cpu") o.cpus.push_back(number<int>(next(), true));
        else if (arg == "--lock-frame-pool") o.lock_frame_pool = true;
        else if (arg == "--cache-dir") o.cache_directory = next();
        else if (arg == "--managed-budget-bytes")
            o.managed_budget = std::make_shared<memory::MemoryBudget>(number(next(), true));
        else if (arg == "--expected-calls") o.expected_calls = number(next(), true);
        else if (arg == "--prepare-budget-us") o.prepare_budget_us = number(next(), true);
        else if (arg == "--mixed-fft") o.mixed_fft_points = number(next());
        else if (arg == "--cache-only") o.cache_only = true;
        else if (arg == "--tune-kernels") o.tune_kernels = true;
        else if (arg == "--retune") o.retune = true;
        else if (arg == "--local-frame-pool") o.local_frame_pool = true;
        else if (arg == "--columns") o.columns = number(next());
        else if (arg == "--memory-budget") o.memory_budget = number(next(), true);
        else if (arg == "--calibration-budget-bytes") o.calibration_budget_bytes = number(next(), true);
        else if (arg == "--frame-bytes") o.frame_bytes = number(next());
        else if (arg == "--simultaneous") o.simultaneous = number(next());
        else if (arg == "--backend") {
            const auto value = next();
            if (value == "auto") o.backend = Parallel::automatic;
            else if (value == "serial") o.backend = Parallel::serial;
            else if (value == "tbb") o.backend = Parallel::tbb;
            else throw std::invalid_argument("invalid backend");
        } else if (arg == "--max-threads") {
            const auto value = next();
            o.max_threads = value == "auto" ? 0 : number(value);
        } else if (arg == "--vendor-threads") {
            vendor_threads = number<std::uint32_t>(next());
        } else if (arg == "--pool-policy") {
            const auto value = next();
            if (value == "auto") o.pool_policy = PoolPolicy::automatic;
            else if (value == "required") o.pool_policy = PoolPolicy::required;
            else throw std::invalid_argument("invalid pool policy");
        } else if (arg == "--numeric") {
            if (o.numeric.size() == max_shapes) throw std::invalid_argument("too many numeric shapes");
            o.numeric.push_back(numeric(next()));
        } else if (arg == "--shape") {
            if (!explicit_shapes) o.shapes.clear();
            explicit_shapes = true;
            if (o.shapes.size() == max_shapes) throw std::invalid_argument("too many shapes");
            o.shapes.push_back(shape(next()));
        }
#if !defined(AXON_NO_BULK) || defined(AXON_LOCAL_RUNTIME)
        else if (arg == "--tune-requests") o.tune_requests = true;
        else if (arg == "--thread") o.workload = Workload::thread;
        else if (arg == "--tune-affinity") o.tune_affinity = true;
#endif
#ifndef AXON_NO_BULK
        else if (arg == "--config" && i == 1) o = load_runtime_options(std::string(next()));
#endif
        else if (arg == "--profile") {
            const auto value = next();
            if (value == "balanced") o.profile = Profile::balanced;
            else if (value == "embedded") o.profile = Profile::embedded;
            else if (value == "latency") o.profile = Profile::latency;
            else if (value == "throughput") o.profile = Profile::throughput;
            else throw std::invalid_argument("invalid profile");
        } else throw std::invalid_argument("unknown or misplaced option, see --help");
    }
    if (vendor_threads) detail::set_vendor_threads(o.numeric, vendor_threads);
    if (inspect_only) {
        inspect(hardware::detect());
        show_rss();
        return 0;
    }
    Runtime runtime(o);
    const auto begin = std::chrono::steady_clock::now();
    const auto& p = runtime.initialize();
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    inspect(p.hardware);
    std::cout << "cpu_limit=" << p.cpu_limit << " selected_numa_node=" << p.numa_node.value_or(-1)
              << " locked_payload=" << p.frame_pool_locked << " placement=";
    if (p.execution_cpus.empty()) std::cout << "inherit";
    for (int id : p.execution_cpus) std::cout << (id == p.execution_cpus.front() ? "" : ",") << id;
    std::cout << '\n';
    for (const auto& plan : p.numeric) std::cout << "numeric=" << plan.diagnostics() << '\n';
    constexpr const char* states[] = {"disabled", "hit", "written", "unavailable"};
    std::cout << "cache=" << states[static_cast<unsigned>(p.cache)] << " init_us="
              << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count()
              << " columns=" << o.columns << " frame_bytes=" << o.frame_bytes
              << " simultaneous=" << o.simultaneous << " math_candidate=" << math::path(p.candidate, 8)
              << "\npool_policy=" << (o.pool_policy == PoolPolicy::required ? "required" : "auto")
              << " memory_budget=" << o.memory_budget
              << " reserved_payload_bytes=" << p.reserved_payload_bytes
              << " calibration_budget_bytes=" << o.calibration_budget_bytes
              << " calibration_peak_bytes=" << p.calibration_peak_bytes
              << "\nmath_skipped=" << p.math_skipped << " frame_skipped=" << p.frame_skipped
              << " request_skipped=" << p.request_skipped << " affinity_skipped=" << p.affinity_skipped
              << "\nbackend=" << (o.backend == Parallel::tbb ? "tbb" :
                                  o.backend == Parallel::serial ? "serial" : "auto")
              << " max_threads=" << (o.max_threads ? std::to_string(o.max_threads) : "auto")
              << " thread_limit=" << p.thread_limit
              << " tbb_version=" << (p.tbb_version.empty() ? "not_loaded" : p.tbb_version)
              << " shape_count=" << p.shape_count << '\n';
    if (const auto stats = runtime.budget_stats())
        std::cout << "managed_limit_bytes=" << stats->limit_bytes << " reserved_bytes=" << stats->reserved_bytes
                  << " peak_bytes=" << stats->peak_bytes << " failures=" << stats->failures
                  << " last_shortfall_bytes=" << stats->last_shortfall_bytes << '\n';
    std::cout << "calibration_incomplete=" << p.calibration_incomplete
              << " mixed_fft_points=" << o.mixed_fft_points
              << " compute_cpu=" << (p.compute_cpu ? std::to_string(*p.compute_cpu) : "inherit") << '\n';
    show("math", p.math_samples);
    show(o.workload == Workload::thread ? "thread_pool" : "frames", p.frame_samples);
    show("thread_requests", p.request_samples);
    show("thread_pinning", p.affinity_samples);
    for (std::size_t i = 0; i < p.shape_count; ++i)
        show_shape(i, p.shapes[i], o);
    std::cout << "selected_kernel=" << math::path(p.kernel, 8)
              << " fixed_pool_bytes=" << (p.pool ? p.pool->bytes * p.pool->limit : 0)
              << " local_frame_pool=" << (p.pool && o.local_frame_pool)
              << " request_slots=" << p.request_slots
              << " peer_cpu=" << (p.peer_cpu ? std::to_string(*p.peer_cpu) : "inherit") << '\n';
    show_rss();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "axon_profile: " << e.what() << '\n';
    return 1;
}
