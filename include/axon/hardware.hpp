#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace axon::hardware {

// Snapshot of what Linux exposes to this thread. A VM can expose a subset
// of the host ISA and synthetic topology. Unknown sizes are zero.
struct NumaNode {
    int id;
    std::vector<int> cpus;
};

enum class CacheSource { unknown, sysfs, sysconf };

[[nodiscard]] constexpr std::string_view cache_source(CacheSource source) noexcept {
    switch (source) {
        case CacheSource::sysfs: return "sysfs";
        case CacheSource::sysconf: return "sysconf";
        default: return "unknown";
    }
}

struct Profile {
    std::string arch, model;
    std::vector<int> cpus;
    bool avx2{}, fma{}, avx512f{};  // x86
    bool neon{}, sve{}, sve2{};     // Arm
    bool hypervisor{};  // x86 CPUID indication. False does not prove bare metal.
    // Data or unified cache hints for the first allowed logical CPU.
    std::size_t line_bytes{}, l1d_bytes{}, l2_bytes{}, l3_bytes{};
    // Tightest visible finite cgroup v2 limits. Missing also covers unreadable
    // or unsupported controllers. CPU quota is bandwidth in units of one CPU.
    std::optional<double> cpu_quota;
    std::optional<std::uint64_t> memory_limit;
    std::uint64_t physical_memory{};  // Guest total, before cgroup limits.

    bool bmi1{}, bmi2{};
    std::optional<bool> realtime_kernel; // unknown when the kernel indicator is not exposed
    std::vector<NumaNode> numa_nodes; // only visible CPUs permitted by affinity

    // machine describes the running kernel. ABI and ISA describe this process.
    std::string machine, abi;
    bool vfp{}; // ARM32 HWCAP_VFP, independent of the calling convention
    bool atomic64_lock_free{}; // observed on a std::atomic<uint64_t> at setup
    std::vector<std::string> compatible; // complete Device Tree tokens, most specific first
    CacheSource line_source{}, l1d_source{}, l2_source{}, l3_source{};

    [[nodiscard]] bool has_compatible(std::string_view) const noexcept;

    // Suggested ceiling for CPU-bound parallelism, not a reservation.
    [[nodiscard]] std::size_t worker_limit() const noexcept;
};

// Call at setup or after changes to affinity or resource limits. Optional
// metadata is best effort. Affinity errors propagate as in task::allowed_cpus.
[[nodiscard]] Profile detect();

}  // namespace axon::hardware
