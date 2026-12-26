#pragma once

#include "../hardware.hpp"

#include <optional>
#include <string_view>
#include <vector>

namespace axon::task {

// Read-only snapshot. An empty optional is unknown. Observing no matching
// IRQs is conclusive only for the affinity lists that were readable.
struct CpuIsolation {
    int cpu{};
    bool allowed{};
    std::optional<int> numa_node;
    std::optional<bool> kernel_isolated, nohz_full;
    std::vector<unsigned> effective_irqs;
};

struct IsolationReport {
    hardware::Profile hardware;
    CpuIsolation rt;
    std::optional<CpuIsolation> helper;
    std::optional<bool> share_core;
    std::optional<int> device_numa_node;
    std::size_t irq_visible{}, irq_readable{};
    bool irq_enumerated{};
    std::optional<bool> cap_sys_nice, cap_ipc_lock;
    std::optional<std::int64_t> sched_rt_period_us, sched_rt_runtime_us;
    // UINT64_MAX means RLIM_INFINITY.
    std::optional<std::uint64_t> memlock_bytes, rtprio, rttime_us, locked_bytes;
    // Device MSI/MSI-X vectors, including control queues. A null overlap
    // means the vector set or its effective affinities could not be verified.
    std::vector<unsigned> network_irqs;
    std::optional<bool> network_irq_overlap;
    std::vector<int> housekeeping_cpus;
    bool sibling_topology_complete{};
};

// With no selection, inspect the first allowed CPU. Never modify affinity,
// IRQ routing, resource limits or scheduler. A PCI address is dddd:bb:dd.f.
[[nodiscard]] IsolationReport inspect_isolation(std::optional<int> rt = {},
                                                std::optional<int> helper = {},
                                                std::string_view pci_device = {},
                                                std::string_view net_device = {});

namespace detail {
[[nodiscard]] std::optional<bool> cpu_list_contains(std::string_view list, int cpu) noexcept;
}

} // namespace axon::task
