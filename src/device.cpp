#include "device_rules.hpp"
#include "net/request_pool.hpp"
#include "numeric_workspace.hpp"
#include "runtime_detail.hpp"
#include <sys/utsname.h>
#include <iomanip>
#include <locale>
#include <sstream>

namespace axon::device {
std::string_view runtime_build_id() noexcept { return AXON_RUNTIME_BUILD; }

std::string hardware_key(const hardware::Profile& h) {
    // A board-compatible token is required on Arm. A shared SoC name or
    // user-mode emulator's /proc/cpuinfo is insufficient for board matching.
    if (h.arch.empty() || h.arch == "unknown" || h.machine.empty() || h.machine == "unknown" ||
        h.abi.empty() || h.abi == "unknown" || h.cpus.empty() ||
        (h.arch == "arm" || h.arch == "aarch64" ? h.compatible.size() < 2 : h.model.empty()))
        return {};
    utsname system{};
    if (uname(&system)) return {};
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << std::quoted(system.release);
    for (int cpu : h.cpus) s << cpu << ',';
    s << std::quoted(h.arch) << std::quoted(h.machine) << std::quoted(h.abi) << std::quoted(h.model);
    for (const auto& token : h.compatible) s << std::quoted(token);
    s << ' ' << h.vfp << h.neon << h.sve << h.sve2 << h.avx2 << h.bmi1 << h.bmi2
      << h.avx512f << h.fma << h.hypervisor << h.atomic64_lock_free
      << (h.realtime_kernel ? (*h.realtime_kernel ? 'R' : 'N') : '?')
      << ' ' << h.cpus.size() << ' ' << std::hexfloat << h.cpu_quota.value_or(-1)
      << ' ' << h.physical_memory << ' ' << h.memory_limit.value_or(UINT64_MAX)
      << ' ' << h.line_bytes << ' ' << h.l1d_bytes << ' ' << h.l2_bytes << ' ' << h.l3_bytes;
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key << std::hex << std::setfill('0') << std::setw(16) << axon::detail::cache::checksum(s.view());
    return key.str();
}

Recommendation detail::resolve(const hardware::Profile& h, const Request& r, std::span<const Rule> rules) {
    auto op = r.operation;
    if (op.op == AXON_NUMERIC_MATMUL) {
        if (!op.lda) op.lda = op.k;
        if (!op.ldb) op.ldb = op.n;
    }
    if (op.struct_size != sizeof(op) || op.abi_version != 1 || op.inplace ||
        (op.precision != 32 && op.precision != 64) ||
        (op.precision == 32 ? axon::detail::WorkspaceLayout::invalid<float>(op) :
                              axon::detail::WorkspaceLayout::invalid<double>(op)))
        throw std::invalid_argument("device plan requires a valid out-of-place numeric shape");
    constexpr auto alignment = memory::block_alignment;
    const axon::detail::NumericExtents extents(op);
    const auto unit = op.precision / 8;
    const auto output = extents.out * unit;
    auto bytes = output;
    if (r.compute_on_worker) {
        if (!r.managed_budget || r.workload != Workload::thread || r.pool_policy != PoolPolicy::required)
            throw std::invalid_argument("numeric worker needs fixed thread storage and a managed budget");
        if (extents.a > 65536 / unit || extents.b > 65536 / unit - extents.a)
            throw std::invalid_argument("worker input exceeds runtime frame limit of 65536 bytes");
        bytes = (extents.a + extents.b) * unit;
    }
    if (bytes > 65536) throw std::invalid_argument("output exceeds runtime frame limit of 65536 bytes");
    const bool thread = r.workload == Workload::thread;
    if (r.queue_slots && !thread) throw std::invalid_argument("queue requires thread workload");
    const auto key = hardware_key(h);
    const Rule* match = nullptr;
    bool ambiguous = false;
    // The first catalogue concerns only local, packed, one-slot GEMM with
    // fixed storage. No extrapolation to other providers, paths or layouts.
    if (!key.empty() && thread && !r.compute_on_worker && r.pool_policy == PoolPolicy::required &&
        op.op == AXON_NUMERIC_MATMUL && op.m == op.n && op.n == op.k &&
        op.lda == op.k && op.ldb == op.n && op.slots <= 1 && !r.retained_frames &&
        op.provider == AXON_NUMERIC_AXON && !op.kernel) {
        for (const auto& rule : rules) {
            if (rule.runtime_build != runtime_build_id() || rule.math_build != axon_math_build_id() ||
                rule.key != key || rule.profile != r.profile || rule.precision != op.precision ||
                rule.side != op.n || (r.memory_budget && *r.memory_budget < bytes * rule.depth) ||
                (r.max_in_flight && *r.max_in_flight != rule.depth) ||
                (r.queue_slots && *r.queue_slots != rule.queue)) continue;
            if (match) { ambiguous = true; match = nullptr; break; }
            match = &rule;
        }
    }
    Recommendation result;
    result.reason = match ? "reviewed" : ambiguous ? "ambiguous" :
                    key.empty() ? "unknown_device" : "no_matching_rule";
    if (match) result.target = match->target;
    auto& o = result.options;
    o.managed_budget = r.managed_budget;
    o.profile = r.profile;
    o.workload = r.workload;
    o.pool_policy = r.pool_policy;
    o.numeric_only = true;
    o.numeric.push_back(op);
    result.max_in_flight = r.max_in_flight.value_or(match ? match->depth : 1);
    const unsigned limit = thread ? 32 : 64;
    if (!result.max_in_flight || result.max_in_flight > limit ||
        r.retained_frames > limit - result.max_in_flight)
        throw std::invalid_argument("device plan exceeds frame count limit");
    o.frame_bytes = bytes;
    o.simultaneous = result.max_in_flight + r.retained_frames;
    if (r.compute_on_worker)
        result.worker_workspace_bytes = (bytes + output + alignment - 1) / alignment * alignment;
    result.frame_payload_bytes = (bytes + alignment - 1) / alignment * alignment * o.simultaneous;
    o.memory_budget = r.memory_budget.value_or(result.frame_payload_bytes);
    if ((o.pool_policy == PoolPolicy::required || o.memory_budget) &&
        o.memory_budget < result.frame_payload_bytes)
        throw std::invalid_argument("frame payload requires " + std::to_string(result.frame_payload_bytes) +
            " bytes, shortfall " + std::to_string(result.frame_payload_bytes - o.memory_budget));
    if (o.memory_budget && o.pool_policy == PoolPolicy::automatic && result.frame_payload_bytes > 1024 * 1024)
        throw std::invalid_argument("frame burst exceeds calibration limit");
    if (thread) {
        o.thread_endpoint = ThreadEndpoint::local;
        o.queue_slots = r.queue_slots.value_or(match ? match->queue : o.simultaneous);
        if (*o.queue_slots < o.simultaneous || *o.queue_slots > limit)
            throw std::invalid_argument("invalid device queue size");
#ifdef AXON_RUNTIME_LOCAL
        result.queue_bytes = bulk::detail::queue_storage_bytes(*o.queue_slots);
#else
        throw std::invalid_argument("local device pipeline requires AXON_WITH_LOCAL");
#endif
        if (o.pool_policy == PoolPolicy::required)
            result.request_payload_bytes = (o.simultaneous + 1) * bulk::detail::request_bytes;
    }
    if (o.pool_policy == PoolPolicy::required) {
        if (o.managed_budget) {
            // Lower bound only. Metadata and the plan itself also need space.
            const auto stats = o.managed_budget->stats();
            const auto remaining = stats.limit_bytes - stats.reserved_bytes;
            const auto minimum = result.frame_payload_bytes + result.request_payload_bytes +
                                 result.queue_bytes + result.worker_workspace_bytes;
            if (minimum > remaining)
                throw std::invalid_argument("fixed storage requires at least " + std::to_string(minimum) +
                    " bytes, shortfall " + std::to_string(minimum - remaining));
        }
        o.optimization = Optimization::manual;
        o.calibration_budget_bytes = 0;
        if (op.provider >= AXON_NUMERIC_OPENBLAS)
            throw std::invalid_argument("required pools do not support vendor operations");
        if (op.op != AXON_NUMERIC_MATMUL && !op.twiddles)
            throw std::invalid_argument("fixed FFT requires caller table");
    }
    return result;
}

Recommendation recommend(const hardware::Profile& h, const Request& r) {
    static constexpr detail::Rule rules[] = {
#include "device_rules.inc"
        {} // sentinel for an empty catalogue
    };
    return detail::resolve(h, r, std::span{rules}.first(std::size(rules) - 1));
}
} // namespace axon::device
