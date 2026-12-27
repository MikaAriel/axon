#include <axon/net/runtime_config.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace axon;

void check(bool ok) {
    if (!ok) throw std::runtime_error("runtime config check failed");
}

struct Fixture {
    char dir[64] = "/tmp/axon-runtime-yaml-XXXXXX";
    Fixture() { check(mkdtemp(dir) != nullptr); }
    ~Fixture() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
    }
    RuntimeOptions load(const std::string& doc) const {
        const auto path = std::string(dir) + "/runtime.yaml";
        std::ofstream out(path);
        out << doc;
        out.close();
        check(out.good());
        return load_runtime_options(path);
    }
};
}  // namespace

int main() {
    Fixture temp;
    const std::string header = "version: 1\nruntime: ";
    const auto defaults = temp.load(header + "{}");
    check(defaults.profile == Profile::balanced && defaults.optimization == Optimization::automatic &&
          defaults.workload == Workload::frames && !defaults.memory_budget && !defaults.tune_affinity &&
          defaults.thread_endpoint == ThreadEndpoint::automatic && !defaults.queue_slots &&
          defaults.cache_directory.empty() && !defaults.retune &&
          defaults.pool_policy == PoolPolicy::automatic && defaults.backend == Parallel::automatic &&
          !defaults.max_threads && defaults.shapes.empty() &&
          defaults.calibration_budget_bytes == 4 * 1024 * 1024);
    const auto managed = temp.load(header +
        "{managed_budget_bytes: 65536, cache_only: true, tune_kernels: true, expected_calls: 1234, "
        "prepare_budget_us: 30, mixed_fft_points: 4096, workload: thread, tune_affinity: true}");
    check(managed.managed_budget->stats().limit_bytes == 65536 && managed.cache_only &&
          managed.tune_kernels && managed.expected_calls == 1234 && managed.prepare_budget_us == 30 &&
          managed.mixed_fft_points == 4096);
    const auto board = temp.load(header + "\n"
        "  profile: embedded\n  optimization: automatic\n  memory_budget: 16384\n"
        "  columns: 128\n  frame_bytes: 2048\n  simultaneous: 8\n"
        "  workload: frames\n  tune_affinity: false\n");
    check(board.profile == Profile::embedded && board.optimization == Optimization::automatic &&
          board.memory_budget == 16384 && board.columns == 128 && board.frame_bytes == 2048 &&
          board.simultaneous == 8 && board.workload == Workload::frames && !board.tune_affinity);
    const auto thread = temp.load(header +
        "{profile: latency, memory_budget: 4096, workload: thread, tune_affinity: true, tune_requests: true, local_frame_pool: true}");
    check(thread.profile == Profile::latency && thread.memory_budget == 4096 &&
          thread.tune_requests && thread.local_frame_pool && thread.workload == Workload::thread && thread.tune_affinity);
    for (const auto* endpoint : {"automatic", "peer"}) {
        const auto parsed = temp.load(header + "{workload: thread, simultaneous: 4, queue_slots: 8,"
             " calibration_budget_bytes: 0, thread_endpoint: " + endpoint + "}");
        Runtime rt(parsed);
        check(rt.initialize().thread_endpoint == ThreadEndpoint::peer && rt.thread_config("sensor").queue_slots == 8);
    }
    const auto local = temp.load(header + "{workload: thread, thread_endpoint: local, queue_slots: 32,"
                                         " calibration_budget_bytes: 0}");
    check(local.thread_endpoint == ThreadEndpoint::local && local.queue_slots == 32);
#ifdef AXON_HAS_LOCAL
    check(Runtime(local).initialize().thread_endpoint == ThreadEndpoint::local);
#else
    try { Runtime unavailable(local); check(false); }
    catch (const std::invalid_argument&) {}
#endif
    const auto manual = temp.load(header + "{profile: throughput, optimization: manual}");
    check(manual.profile == Profile::throughput && manual.optimization == Optimization::manual);
    check(temp.load(header + "{profile: balanced}").profile == Profile::balanced);

    const auto automatic = temp.load(header + "{pool_policy: auto, calibration_budget_bytes: 0,"
        " parallel: {backend: auto, max_threads: auto}, shapes: []}");
    check(automatic.pool_policy == PoolPolicy::automatic && !automatic.calibration_budget_bytes &&
          automatic.backend == Parallel::automatic && !automatic.max_threads && automatic.shapes.empty());
    const auto fixed = temp.load(header +
        "{pool_policy: required, memory_budget: 16384, parallel: {backend: serial}}");
    check(fixed.pool_policy == PoolPolicy::required && fixed.backend == Parallel::serial);
    const auto batch = temp.load(header + R"(
  memory_budget: 16384
  calibration_budget_bytes: 204800
  parallel: {backend: tbb, max_threads: 4}
  shapes:
    - {rows: 8, cols: 256}
    - {rows: 3, cols: 10, col_stride_bytes: 40, batch: 2, seeded: true}
    - {row_stride_bytes: 104, col_stride_bytes: 8, cols: 12, rows: 6, seeded: false}
)");
    check(batch.pool_policy == PoolPolicy::automatic && batch.calibration_budget_bytes == 204800 &&
          batch.backend == Parallel::tbb && batch.max_threads == 4 && batch.shapes.size() == 3);
    const auto& a = batch.shapes[0];
    const auto& b = batch.shapes[1];
    const auto& c = batch.shapes[2];
    check(a.rows == 8 && a.cols == 256 && a.row_stride_bytes == 2048 && a.col_stride_bytes == 8 &&
          a.seeded == 0 && a.batch == 1);
    check(b.cols == 10 && b.row_stride_bytes == 400 && b.col_stride_bytes == 40 &&
          b.seeded == 1 && b.batch == 2);
    check(c.row_stride_bytes == 104 && !c.seeded);

    const auto numeric = temp.load(header + R"(
  calibration_budget_bytes: 0
  numeric:
    shapes:
      - {op: matmul, dtype: f32, m: 2, n: 3, k: 5, ldb: 7}
      - {op: ifft, dtype: f64, n: 32, inplace: true, slots: 2}
    matmul: axon
    fft: auto
    vendor_threads: 1
)");
    Runtime runtime(numeric);
    const auto& prepared = runtime.initialize().numeric;
    check(prepared.size() == 2 && prepared[0].options().lda == 5 && prepared[0].options().ldb == 7 &&
          prepared[0].options().provider == AXON_NUMERIC_AXON && prepared[1].options().slots == 2 &&
          prepared[1].options().inplace && prepared[1].options().op == AXON_NUMERIC_IFFT);
    const auto threaded = temp.load(header + R"(
  numeric:
    vendor_threads: 2
    matmul: onemkl
    fft: onemkl
    shapes:
      - {op: fft, dtype: f32, n: 16}
      - {op: matmul, dtype: f64, m: 4, n: 4, k: 4}
)");
    check(threaded.numeric.size() == 2 && threaded.numeric[0].vendor_threads == 1 &&
          threaded.numeric[1].vendor_threads == 2 && threaded.numeric[1].provider == AXON_NUMERIC_ONEMKL);
    unsigned rejected = 0;
    auto reject = [&](const std::string& doc) {
        try { (void)temp.load(doc); }
        catch (const std::invalid_argument&) { ++rejected; return; }
        throw std::runtime_error("invalid runtime configuration accepted: " + doc);
    };
    const auto valid = header + "{}\n";
    reject(valid + "---\n" + valid);
    reject("version: 1\n" + valid);
    reject(valid + "runtime: {}\n");
    reject(valid + "extra: true");
    for (const auto* doc : {"", "[]", "version: 1", "runtime: {}", "version: 2\nruntime: {}",
                            "version: 1\nruntime: []", "version: 1\nruntime: null", "runtime: ["})
        reject(doc);
    for (const auto* fields : {"profile: latency, profile: balanced", "extra: true",
         "cache_directory: /tmp", "retune: true", "profile: fast", "profile: {}",
         "optimization: auto", "workload: rpc", "memory_budget: -1", "memory_budget: 0x10",
         "memory_budget: 18446744073709551616", "columns: 0", "columns: 2.1",
         "frame_bytes: -1", "frame_bytes: 0", "simultaneous: 0", "simultaneous: [4]",
         "thread_endpoint: rpc", "thread_endpoint: peer, thread_endpoint: local", "queue_slots: 0",
         "queue_slots: 33", "queue_slots: -1", "queue_slots: 4, queue_slots: 8",
         "pool_policy: force", "pool_policy: auto, pool_policy: required",
         "calibration_budget_bytes: -1", "calibration_budget_bytes: 0x10",
         "parallel: []", "parallel: {backend: fast}", "parallel: {backend: auto, backend: serial}",
         "parallel: {max_threads: -1}", "parallel: {max_threads: 0}", "parallel: {threads: 4}",
         "parallel: {max_threads: 1, max_threads: 4}", "parallel: {}, parallel: {}",
         "numeric: {vendor_threads: 2}", "numeric: {fft: openblas}", "numeric: {matmul: bogus}",
         "numeric: {vendor_threads: 0}",
         "numeric: {matmul: onemkl, vendor_threads: 2, shapes: [{op: fft, dtype: f32, n: 8}]}",
         "numeric: {matmul: openblas, vendor_threads: 2, shapes: [{op: matmul, dtype: f32, m: 4, n: 4, k: 4}]}",
         "numeric: {matmul: onemkl, vendor_threads: 2147483648, shapes: [{op: matmul, dtype: f32, m: 4, n: 4, k: 4}]}",
         "numeric: {shapes: [{op: rfft, dtype: f32, n: 64, inplace: true}]}",
         "numeric: {shapes: [{op: fft, dtype: f32, n: 9}]}",
         "numeric: {shapes: [{op: matmul, dtype: f32, n: 3, m: 2, k: 4, lda: 2}]}",
         "numeric: {shapes: [{op: matmul, op: fft, dtype: f32, n: 8}]}",
         "shapes: {}", "shapes: [1]", "shapes: [], shapes: []", "shapes: [{cols: 4}]",
         "shapes: [{rows: 4}]", "shapes: [{rows: 0, cols: 4}]",
         "shapes: [{rows: 1, cols: 2, cols: 3}]", "shapes: [{rows: 1, cols: 2, typo: 3}]",
         "shapes: [{rows: 1, cols: 2, row_stride_bytes: 0}]",
         "shapes: [{rows: 1, cols: 2, col_stride_bytes: 0}]",
         "shapes: [{rows: 1, cols: 2, batch: 0}]", "shapes: [{rows: 1, cols: 2, batch: 4294967296}]",
         "shapes: [{rows: 1, cols: 2, seeded: 1}]", "shapes: [{rows: 1, cols: 18446744073709551615}]",
         "tune_requests: 1", "local_frame_pool: 0", "tune_affinity: yes", "tune_affinity: 1", "tune_affinity: null", "profile: \"a\\0b\""})
        reject(header + "{" + fields + "}");
    std::string many = header + "\n  shapes:\n";
    for (unsigned i = 1; i <= max_shapes; ++i)
        many += "    - {rows: 1, cols: " + std::to_string(i) + "}\n";
    check(temp.load(many).shapes.size() == max_shapes);
    reject(many + "    - {rows: 2, cols: 5}\n");
    std::cout << "PASS runtime YAML v1, " << rejected << " rejected documents\n";
}
