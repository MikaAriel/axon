#include <axon/task/isolation.hpp>

#include <charconv>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
using namespace axon::task;
void field(std::string_view name, auto value, bool limit = false) {
    std::cout << ",\"" << name << "\":";
    if (!value) std::cout << "null";
    else if (limit && static_cast<std::uint64_t>(*value) == UINT64_MAX) std::cout << "\"unlimited\"";
    else std::cout << *value;
}
void list(const auto& values) {
    std::cout << '[';
    bool first = true;
    for (auto v : values) {
        if (!first) std::cout << ',';
        first = false;
        std::cout << v;
    }
    std::cout << ']';
}
void cpu(const CpuIsolation& c) {
    std::cout << "{\"cpu\":" << c.cpu << ",\"allowed\":" << c.allowed;
    field("numa", c.numa_node);
    field("isolated", c.kernel_isolated);
    field("nohz_full", c.nohz_full);
    std::cout << ",\"effective_irqs\":";
    list(c.effective_irqs);
    std::cout << '}';
}
int number(std::string_view s) {
    int value{};
    const auto end = s.data() + s.size();
    auto [ptr, ec] = std::from_chars(s.data(), end, value);
    if (ec != std::errc{} || ptr != end || value < 0) throw std::invalid_argument("invalid CPU ID");
    return value;
}
// Report allocation controls the kernel actually exposes. A missing mount or
// unreadable sysfs file does not prove the hardware lacks the feature.
std::optional<unsigned long long> control(const char* path, int base=10) {
    std::ifstream file(path);
    std::string value;
    if (!(file >> value)) return {};
    unsigned long long result{};
    const auto end=value.data()+value.size();
    const auto parsed=std::from_chars(value.data(),end,result,base);
    if (parsed.ec!=std::errc{} || parsed.ptr!=end) return {};
    return result;
}
} // namespace

int main(int argc, char** argv) try {
    std::optional<int> rt, helper;
    std::string_view pci, device;
    for (int i = 1; i < argc; ++i) {
        std::string_view option(argv[i]);
        if (option == "--help") {
            std::cout << "axon_rt_profile [--rt-cpu ID] [--helper-cpu ID] [--pci-device dddd:bb:dd.f] [--net-device IFACE]\n";
            return 0;
        }
        if (++i == argc) throw std::invalid_argument("missing option value");
        if (option == "--rt-cpu" && !rt) rt = number(argv[i]);
        else if (option == "--helper-cpu" && !helper) helper = number(argv[i]);
        else if (option == "--pci-device" && pci.empty() && *argv[i]) pci = argv[i];
        else if (option == "--net-device" && device.empty() && *argv[i]) device = argv[i];
        else throw std::invalid_argument("unknown or repeated option");
    }
    const auto r = inspect_isolation(rt, helper, pci, device);
    std::cout << std::boolalpha << "{\"allowed_cpus\":";
    list(r.hardware.cpus);
    field("cpu_quota", r.hardware.cpu_quota);
    field("rt_kernel", r.hardware.realtime_kernel);
    field("sched_rt_period_us", r.sched_rt_period_us);
    field("sched_rt_runtime_us", r.sched_rt_runtime_us);
    field("cap_sys_nice", r.cap_sys_nice);
    field("cap_ipc_lock", r.cap_ipc_lock);
    field("rtprio", r.rtprio, true);
    field("rttime_us", r.rttime_us, true);
    field("memlock_bytes", r.memlock_bytes, true);
    field("locked_bytes", r.locked_bytes);
    std::cout << ",\"irq_enumerated\":" << r.irq_enumerated << ",\"irq_visible\":" << r.irq_visible
              << ",\"irq_readable\":" << r.irq_readable << ",\"rt\":";
    cpu(r.rt);
    std::cout << ",\"helper\":";
    if (r.helper) cpu(*r.helper);
    else std::cout << "null";
    field("share_core", r.share_core);
    std::cout << ",\"housekeeping_cpus\":";
    list(r.housekeeping_cpus);
    std::cout << ",\"sibling_topology_complete\":" << r.sibling_topology_complete;
    std::cout << ",\"network_irqs\":";
    list(r.network_irqs);
    field("network_irq_overlap", r.network_irq_overlap);
    field("device_numa", r.device_numa_node);
    field("l3_cat_way_mask", control("/sys/fs/resctrl/info/L3/cbm_mask",16));
    field("l3_cat_min_bits", control("/sys/fs/resctrl/info/L3/min_cbm_bits"));
    field("mba_min_bandwidth", control("/sys/fs/resctrl/info/MB/min_bandwidth"));
    field("mba_bandwidth_granularity", control("/sys/fs/resctrl/info/MB/bandwidth_gran"));
    std::cout << "}\n";
} catch (const std::exception& e) {
    std::cerr << "axon_rt_profile: " << e.what() << '\n';
    return 2;
}
