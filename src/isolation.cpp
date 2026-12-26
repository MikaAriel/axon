#include <axon/task/isolation.hpp>

#include <linux/capability.h>
#include <net/if.h>
#include <sys/resource.h>

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace axon::task {
namespace {
namespace fs = std::filesystem;

template<class T> bool parse(std::string_view s, T& n, int base = 10) noexcept {
    if (s.empty()) return false;
    const auto end = s.data() + s.size();
    auto [p, ec] = std::from_chars(s.data(), end, n, base);
    return ec == std::errc{} && p == end;
}

std::optional<std::string> read_line(const fs::path& path) {
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file, line)) return {};
    return line;
}

constexpr auto cpu_root = "/sys/devices/system/cpu";

std::optional<bool> in_file(const fs::path& path, int cpu) {
    if (const auto line = read_line(path)) return detail::cpu_list_contains(*line, cpu);
    return {};
}

std::optional<std::uint64_t> soft_limit(int resource) {
    rlimit value{};
    if (::getrlimit(resource, &value) != 0) return {};
    return value.rlim_cur == RLIM_INFINITY ? UINT64_MAX : static_cast<std::uint64_t>(value.rlim_cur);
}

std::optional<int> pci_node(std::string_view address) {
    if (address.empty()) return {};
    if (address.size() == 16 && address.starts_with("0000")) address.remove_prefix(4);
    unsigned domain{}, bus{}, device{}, function{};
    if (address.size() != 12 || address[4] != ':' || address[7] != ':' || address[10] != '.' ||
        !parse(address.substr(0, 4), domain, 16) || !parse(address.substr(5, 2), bus, 16) ||
        !parse(address.substr(8, 2), device, 16) || device > 31 ||
        !parse(address.substr(11, 1), function, 16) || function > 7)
        throw std::invalid_argument("expected PCI address dddd:bb:dd.f");
    std::string id(address);
    for (char& ch : id) if (ch >= 'A' && ch <= 'F') ch += 'a' - 'A';
    int node{};
    const auto value = read_line(fs::path("/sys/bus/pci/devices") / id / "numa_node");
    if (value && parse(*value, node) && node >= 0) return node;
    return {};
}

CpuIsolation inspect_cpu(const hardware::Profile& hw, int id) {
    if (id < 0) throw std::invalid_argument("CPU ID must be nonnegative");
    CpuIsolation cpu{};
    cpu.cpu = id;
    cpu.allowed = std::ranges::find(hw.cpus, id) != hw.cpus.end();
    for (const auto& n : hw.numa_nodes)
        if (std::ranges::find(n.cpus, id) != n.cpus.end()) cpu.numa_node = n.id;
    cpu.kernel_isolated = in_file(fs::path(cpu_root) / "isolated", id);
    cpu.nohz_full = in_file(fs::path(cpu_root) / "nohz_full", id);
    return cpu;
}

void read_device_irqs(IsolationReport& r, std::string_view name) {
    if (name.empty()) return;
    if (name == "." || name == ".." || name.size() >= IFNAMSIZ ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
            != std::string_view::npos)
        throw std::invalid_argument("invalid network interface");
    std::error_code ec;
    auto device = fs::canonical(fs::path("/sys/class/net") / name / "device", ec);
    if (ec) return; // e.g. a software interface or hidden sysfs
    if (device.filename().string().starts_with("virtio")) device = device.parent_path();
    for (fs::directory_iterator it(device / "msi_irqs", ec), end; !ec && it != end; it.increment(ec)) {
        unsigned irq{};
        if (parse(it->path().filename().string(), irq)) r.network_irqs.push_back(irq);
    }
    if (ec) r.network_irqs.clear();
    std::ranges::sort(r.network_irqs);
}

void read_irqs(IsolationReport& r) {
    std::error_code ec;
    std::size_t device_readable{};
    for (fs::directory_iterator it("/proc/irq", ec), end; !ec && it != end; it.increment(ec)) {
        unsigned irq{};
        if (!parse(it->path().filename().string(), irq)) continue;
        ++r.irq_visible;
        auto list = read_line(it->path() / "effective_affinity_list");
        if (!list) continue;
        auto hits = detail::cpu_list_contains(*list, r.rt.cpu);
        if (!hits) continue;
        ++r.irq_readable;
        if (std::ranges::binary_search(r.network_irqs, irq)) ++device_readable;
        if (*hits) r.rt.effective_irqs.push_back(irq);
        if (r.helper && detail::cpu_list_contains(*list, r.helper->cpu).value_or(false))
            r.helper->effective_irqs.push_back(irq);
    }
    r.irq_enumerated = !ec;
    std::ranges::sort(r.rt.effective_irqs);
    if (r.helper) std::ranges::sort(r.helper->effective_irqs);
    if (!r.network_irqs.empty()) {
        for (auto irq : r.network_irqs) {
            if (std::ranges::binary_search(r.rt.effective_irqs, irq) ||
                (r.helper && std::ranges::binary_search(r.helper->effective_irqs, irq))) {
                r.network_irq_overlap = true;
                return;
            }
        }
        if (!ec && device_readable == r.network_irqs.size()) r.network_irq_overlap = false;
    }
}

// Exclude SMT siblings of both periodic threads from proposed I/O placement.
void housekeeping(IsolationReport& r) {
    auto siblings = [](int cpu) {
        return read_line(fs::path(cpu_root) / ("cpu" + std::to_string(cpu)) /
                         "topology/thread_siblings_list");
    };
    auto rt = siblings(r.rt.cpu);
    auto helper = r.helper ? siblings(r.helper->cpu) : rt;
    r.sibling_topology_complete = rt && helper &&
        detail::cpu_list_contains(*rt, r.rt.cpu).value_or(false) &&
        detail::cpu_list_contains(*helper, r.helper ? r.helper->cpu : r.rt.cpu).value_or(false);
    for (int cpu : r.hardware.cpus) {
        if (cpu == r.rt.cpu || (r.helper && cpu == r.helper->cpu)) continue;
        if (rt && detail::cpu_list_contains(*rt, cpu).value_or(false)) continue;
        if (helper && detail::cpu_list_contains(*helper, cpu).value_or(false)) continue;
        r.housekeeping_cpus.push_back(cpu);
    }
}

void read_permissions(IsolationReport& r) {
    auto sysctl = [](const char* name) -> std::optional<std::int64_t> {
        std::int64_t value{};
        if (const auto s = read_line(name); s && parse(*s, value)) return value;
        return {};
    };
    r.sched_rt_period_us = sysctl("/proc/sys/kernel/sched_rt_period_us");
    r.sched_rt_runtime_us = sysctl("/proc/sys/kernel/sched_rt_runtime_us");
    r.memlock_bytes = soft_limit(RLIMIT_MEMLOCK);
    r.rtprio = soft_limit(RLIMIT_RTPRIO);
    r.rttime_us = soft_limit(RLIMIT_RTTIME);
    std::ifstream file("/proc/thread-self/status");
    for (std::string line; std::getline(file, line); ) {
        const auto start = line.find_first_not_of(" \t", line.find(':') + 1);
        std::uint64_t value{};
        if (start == std::string::npos) continue;
        auto s = std::string_view(line).substr(start);
        if (line.starts_with("CapEff:") && parse(s, value, 16)) {
            r.cap_sys_nice = value & (std::uint64_t{1} << CAP_SYS_NICE);
            r.cap_ipc_lock = value & (std::uint64_t{1} << CAP_IPC_LOCK);
        } else if (line.starts_with("VmLck:") && s.ends_with(" kB") &&
                   parse(s.substr(0, s.size() - 3), value) && value <= UINT64_MAX / 1024) {
            r.locked_bytes = value * 1024;
        }
    }
}
} // namespace

std::optional<bool> detail::cpu_list_contains(std::string_view list, int cpu) noexcept {
    if (cpu < 0) return {};
    bool matched{};
    while (!list.empty()) {
        const auto comma = list.find(',');
        const auto item = list.substr(0, comma);
        const auto dash = item.find('-');
        int lo{}, hi{};
        if (!parse(item.substr(0, dash), lo) || lo < 0) return {};
        if (dash == std::string_view::npos) hi = lo;
        else if (!parse(item.substr(dash + 1), hi) || hi < lo) return {};
        matched |= lo <= cpu && cpu <= hi;
        if (comma == std::string_view::npos) break;
        list.remove_prefix(comma + 1);
        if (list.empty()) return {};
    }
    return matched;
}

IsolationReport inspect_isolation(std::optional<int> rt, std::optional<int> helper,
                                   std::string_view pci_device, std::string_view net_device) {
    IsolationReport r;
    r.hardware = hardware::detect();
    if (r.hardware.cpus.empty()) throw std::runtime_error("empty effective CPU mask");
    r.rt = inspect_cpu(r.hardware, rt.value_or(r.hardware.cpus.front()));
    if (helper) {
        r.helper = inspect_cpu(r.hardware, *helper);
        const auto topology = fs::path(cpu_root) / ("cpu" + std::to_string(r.rt.cpu)) / "topology";
        if (*helper == r.rt.cpu) r.share_core = true;
        else r.share_core = in_file(topology / "thread_siblings_list", *helper);
    }
    r.device_numa_node = pci_node(pci_device);
    housekeeping(r);
    read_device_irqs(r, net_device);
    read_permissions(r);
    read_irqs(r);
    return r;
}

} // namespace axon::task
