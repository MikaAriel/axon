#include "runtime_detail.hpp"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <locale>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <gnu/libc-version.h>
#endif

namespace axon::detail {
using benchmark::Samples;
namespace cache {
constexpr std::size_t maximum_size = 64 * 1024;

// Non-secret file identifier and accidental corruption check. Never deserialize
// executable choices, pointers, CPU IDs or pool limits from the cache.
std::uint64_t checksum(std::string_view text) {
    std::uint64_t value = 14695981039346656037ULL;
    for (unsigned char c : text) value = (value ^ c) * 1099511628211ULL;
    return value;
}

std::string identity(const RuntimeOptions& o, const RuntimePlan& p, bool numeric) {
    const auto& h = p.hardware;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    struct utsname os{};
    uname(&os);
    out << "AXON/6 " << AXON_RUNTIME_BUILD << ' ' << axon_math_build_id() << ' ' << os.release << ' '
        << h.arch << ' ' << h.model.size() << ' ' << h.model << ' '
        << h.hypervisor << h.avx2 << h.fma << h.bmi1 << h.bmi2 << h.avx512f << h.neon << h.sve << h.sve2 << ' '
        << h.line_bytes << ' ' << h.l1d_bytes << ' ' << h.l2_bytes << ' ' << h.l3_bytes << ' '
        << h.physical_memory << ' ' << h.memory_limit.value_or(UINT64_MAX) << ' '
        << std::hexfloat << h.cpu_quota.value_or(-1) << ' ' << static_cast<int>(p.candidate) << ' '
        << static_cast<int>(o.profile) << ' ' << o.memory_budget << ' ' << o.columns << ' '
        << o.frame_bytes << ' ' << o.simultaneous << ' ' << static_cast<int>(o.workload) << ' '
        << bool(o.managed_budget) << ' ' << (o.managed_budget ? o.managed_budget->stats().limit_bytes : 0)
        << ' ' << o.mixed_fft_points << ' ' << o.tune_affinity << o.tune_requests << o.local_frame_pool << ' '
        << static_cast<int>(o.pool_policy) << ' ' << (numeric ? 0 : o.calibration_budget_bytes) << ' '
        << static_cast<int>(o.backend) << ' ' << o.max_threads << ' '
        << p.thread_limit << ' ' << p.tbb_version << ' ' << p.shape_count;
    for (std::size_t i = 0; i < p.shape_count; ++i) {
        const auto& e = p.shapes[i];
        const auto& s = e.shape;
        out << ' ' << s.rows << ' ' << s.cols << ' ' << s.row_stride_bytes << ' '
            << s.col_stride_bytes << ' ' << s.seeded << ' ' << s.batch << ' '
            << static_cast<int>(e.candidate) << ' ' << (!numeric && e.skipped);
    }
#ifdef __GLIBC__
    out << " glibc-" << gnu_get_libc_version();
#endif
    // The cost of repeated large frees can change with allocator settings.
    for (auto name : {"MALLOC_TRIM_THRESHOLD_", "MALLOC_MMAP_THRESHOLD_", "MALLOC_ARENA_MAX",
                      "GLIBC_TUNABLES", "LD_PRELOAD"}) {
        if (const auto* value = std::getenv(name)) out << ' ' << name << '=' << checksum(value);
    }
    out << " platform " << checksum(h.abi) << ' ' << checksum(h.machine) << ' '
        << h.vfp << h.atomic64_lock_free
        << (h.realtime_kernel ? (*h.realtime_kernel ? 'R' : 'N') : '?')
        << ' ' << h.compatible.size();
    for (const auto& token : h.compatible) out << ' ' << checksum(token);
    out << " execution " << p.cpu_limit << ' ' << p.numa_node.value_or(-1) << ' '
        << o.worker_cpu.value_or(-1) << ' ' << bool(o.realtime);
    for (auto id : p.execution_cpus) out << ' ' << id;
    if (o.workload == Workload::thread) {
        out << " endpoint " << static_cast<int>(p.thread_endpoint) << " queue " << p.queue_slots;
        if (o.realtime) {
            const auto& rt = *o.realtime;
            out << " rt " << static_cast<int>(rt.scheduler) << ' ' << rt.priority << ' '
                << rt.stack_prefault_bytes << ' ' << rt.lock_stack << rt.lock_pools
                << rt.require_rt_kernel << rt.spsc << rt.lock_queue;
        }
    }
    out << " cpus";
    for (auto id : h.cpus) out << ' ' << id;
    out << '\n';
    return out.str();
}

std::filesystem::path filename(const RuntimeOptions& o, std::string_view key) {
    return o.cache_directory / ("axon-" + std::to_string(checksum(key)) + ".profile");
}

void write_sample(std::ostream& out, const Samples& s) {
    out << s.base_median_ns << ' ' << s.base_p95_ns << ' '
        << s.candidate_median_ns << ' ' << s.candidate_p95_ns << ' '
        << s.wins << ' ' << s.pairs << ' ' << s.ties << '\n';
}

bool parse(std::istream& in, Samples& s, bool expected) {
    if (!(in >> s.base_median_ns >> s.base_p95_ns >> s.candidate_median_ns >>
          s.candidate_p95_ns >> s.wins >> s.pairs >> s.ties)) return false;
    if (!expected) return s == Samples{};
    return s.pairs == 20 && s.wins <= s.pairs && s.ties <= s.pairs - s.wins &&
           s.base_median_ns && s.base_median_ns <= s.base_p95_ns &&
           s.candidate_median_ns && s.candidate_median_ns <= s.candidate_p95_ns;
}

std::string load(const RuntimeOptions& o, std::string_view key, std::size_t capacity) {
    const auto path = filename(o, key);
    // Numeric records only. Reject oversize or partial reads.
    if (key.size() > maximum_size) return {};
    std::string text(key.size() + capacity, '\0');
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    if (fd < 0) return {};
    struct stat st{};
    const bool regular = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid()
                         && !(st.st_mode & 0022);
    const auto bytes = regular ? read(fd, text.data(), text.size()) : -1;
    close(fd);
    if (bytes <= 0 || bytes != st.st_size || static_cast<std::size_t>(bytes) > maximum_size)
        return {};
    text.resize(bytes);
    if (!text.starts_with(key)) return {};

    return text;
}

bool save(const RuntimeOptions& o, std::string_view key, std::string_view text) {
    const auto path = filename(o, key);
    if (text.size() > maximum_size) return false;
    auto tmp = path.string() + ".XXXXXX";
    const int fd = mkostemp(tmp.data(), O_CLOEXEC);
    if (fd < 0) return false;
    const auto bytes = write(fd, text.data(), text.size());
    const bool closed = close(fd) == 0;
    if (closed && bytes == static_cast<ssize_t>(text.size()) &&
        rename(tmp.c_str(), path.c_str()) == 0) return true;
    unlink(tmp.c_str());
    return false;
}
}  // namespace cache

namespace {
std::string encode(const std::string& key, const RuntimePlan& p) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << key;
    for (const auto& s : {p.math_samples, p.frame_samples, p.request_samples, p.affinity_samples})
        cache::write_sample(out, s);
    for (std::size_t i = 0; i < p.shape_count; ++i) {
        for (const auto& sample : p.shapes[i].distributions) cache::write_sample(out, sample);
        for (const auto& sample : p.shapes[i].parallel) cache::write_sample(out, sample);
        for (const auto& sample : p.shapes[i].dispatch) cache::write_sample(out, sample);
    }
    const auto digest = cache::checksum(out.view());
    out << digest << '\n';
    return out.str();
}

}  // namespace

bool load_samples(const RuntimeOptions& o, RuntimePlan& p) {
    const auto key = cache::identity(o, p);
    const auto text = cache::load(o, key, 640 + p.shape_count * 1280);
    if (text.empty()) return false;
    std::istringstream in(text.substr(key.size()));
    in.imbue(std::locale::classic());
    auto next = p;
    const bool optional = o.pool_policy == PoolPolicy::automatic;
    if (!cache::parse(in, next.math_samples, p.candidate != math::Kernel::baseline && !p.math_skipped) ||
        !cache::parse(in, next.frame_samples, optional && o.memory_budget && !p.frame_skipped) ||
        !cache::parse(in, next.request_samples, optional && o.tune_requests && !p.request_skipped) ||
        !cache::parse(in, next.affinity_samples, o.tune_affinity && p.hardware.worker_limit() > 1 &&
                                         !p.affinity_skipped)) return false;
    for (std::size_t i = 0; i < p.shape_count; ++i) {
        auto& e = next.shapes[i];
        for (auto& sample : e.distributions)
            if (!cache::parse(in, sample, !e.skipped && e.candidate != math::Kernel::baseline)) return false;
        for (std::size_t j = 0; j < e.parallel.size(); ++j) {
            const auto n = 2u << j;
            if (!cache::parse(in, e.parallel[j], !e.skipped && o.backend == Parallel::automatic &&
                       n <= p.thread_limit && n <= e.shape.batch)) return false;
        }
        for (std::size_t j = 0; j < e.dispatch.size(); ++j) {
            const auto& trial = e.parallel[j];
            if (!cache::parse(in, e.dispatch[j], tuner::accept_parallel(trial, o.profile))) return false;
        }
    }
    if (text != encode(key, next)) return false;
    p = std::move(next);
    return true;
}

bool save_samples(const RuntimeOptions& o, const RuntimePlan& p) {
    const auto key = cache::identity(o, p);
    return cache::save(o, key, encode(key, p));
}
}  // namespace axon::detail
