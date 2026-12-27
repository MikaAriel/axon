#include "hardware_detail.hpp"

#include <axon/task/thread.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <climits>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>
#include <sys/inotify.h>
#include <sys/utsname.h>
#include <unistd.h>

#if defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#elif defined(__arm__) || defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace axon::hardware {
namespace {
using std::string_view;
using std::uint64_t;
namespace fs = std::filesystem;

void read_isa(Profile& p) {
    struct utsname info{};
    p.machine = uname(&info) == 0 ? info.machine : "unknown";
    p.abi = sizeof(long) == 8 ? "lp64" : "ilp32";
    p.atomic64_lock_free = std::atomic<std::uint64_t>{}.is_lock_free();
#if defined(__i386__) || defined(__x86_64__)
    p.arch = sizeof(void*) == 8 ? "x86_64" : "x86";
    __builtin_cpu_init();
    p.avx2 = __builtin_cpu_supports("avx2");
    p.avx512f = __builtin_cpu_supports("avx512f");
    p.bmi1 = __builtin_cpu_supports("bmi");
    p.bmi2 = __builtin_cpu_supports("bmi2");
    p.fma = __builtin_cpu_supports("fma");
    unsigned a, b, c, d;
    p.hypervisor = __get_cpuid(1, &a, &b, &c, &d) && (c & (1u << 31));
    // The x86 guest can have a different CPU model from /proc/cpuinfo
    // under user-mode emulation. Prefer its CPUID brand string.
    if (__get_cpuid_max(0x80000000, nullptr) >= 0x80000004) {
        char brand[49]{};
        for (unsigned i = 0; i < 3; ++i) {
            unsigned words[4];
            __cpuid(0x80000002 + i, words[0], words[1], words[2], words[3]);
            std::memcpy(brand + 16 * i, words, 16);
        }
        p.model = brand;
    }
#elif defined(__aarch64__)
    p.arch = "aarch64";
    const auto caps = getauxval(AT_HWCAP);
    p.neon = caps & HWCAP_ASIMD;
#ifdef HWCAP_SVE
    p.sve = caps & HWCAP_SVE;
#endif
#ifdef HWCAP2_SVE2
    p.sve2 = p.sve && (getauxval(AT_HWCAP2) & HWCAP2_SVE2);
#endif
#elif defined(__arm__)
    p.arch = "arm";
#if defined(__ARM_PCS_VFP)
    p.abi = "eabihf";
#elif defined(__ARM_EABI__)
    p.abi = "eabi";
#else
    p.abi = "unknown";
#endif
    const auto caps = getauxval(AT_HWCAP);
    p.neon = caps & HWCAP_NEON;
    p.vfp = caps & HWCAP_VFP;
#else
    p.arch = p.machine;
#endif
}

std::optional<uint64_t> number(string_view text) {
    if (text.empty()) return {};
    uint64_t result;
    const auto end = text.data() + text.size();
    auto [next, error] = std::from_chars(text.data(), end, result);
    if (error != std::errc{} || next != end) return {};
    return result;
}

// Use /proc/cpuinfo for display only. On arm64 Linux often supplies just
// the implementer and part IDs, without a human-readable model name.
std::string model_name(int cpu) {
    std::ifstream input("/proc/cpuinfo");
    std::string line, model, implementer, part;
    bool selected = false;
    while (std::getline(input, line)) {
        const auto colon = line.find(':');
        const auto start = line.find_first_not_of(" \t", colon + 1);
        if (colon == line.npos || start == line.npos) continue;
        auto key = string_view(line).substr(0, colon);
        key = key.substr(0, key.find_last_not_of(" \t") + 1);
        auto value = string_view(line).substr(start);
        if (key == "processor") {
            if (selected) break;
            selected = number(value) == static_cast<unsigned>(cpu);
        }
        if (!selected) continue;
        if (key == "model name") model = value;
        if (key == "CPU implementer") implementer = value;
        if (key == "CPU part") part = value;
    }
#if defined(__arm__) || defined(__aarch64__)
    // A user-mode emulator may pass through an unrelated host cpuinfo.
    if (implementer.empty()) return {};
#endif
    if (model.empty() && !implementer.empty() && !part.empty())
        return "implementer " + implementer + " part " + part;
    return model;
}

std::string read_line(const fs::path& file) {
    std::string text;
    std::getline(std::ifstream(file), text);
    return text;
}

std::size_t cache_size(string_view text) {
    std::size_t scale = 1;
    if (text.ends_with('K')) scale = 1024;
    if (text.ends_with('M')) scale = 1024 * 1024;
    if (scale != 1) text.remove_suffix(1);
    const auto amount = number(text);
    if (!amount || *amount > std::numeric_limits<std::size_t>::max() / scale) return 0;
    return *amount * scale;
}

} // namespace

std::vector<std::string> detail::read_compatible(std::istream& input) {
    // Reject partial, oversized or malformed properties as a whole. A
    // truncated token must never look like a valid, shorter board name.
    std::array<char, 4097> data;
    input.read(data.data(), data.size());
    if (!input.eof() || input.bad() || input.gcount() <= 0) return {};
    string_view text(data.data(), static_cast<std::size_t>(input.gcount()));
    std::vector<std::string> entries;
    while (!text.empty()) {
        const auto end = text.find('\0');
        if (!end || end == string_view::npos) return {};
        const auto value = text.substr(0, end);
        if (std::ranges::any_of(value, [](unsigned char c) { return c < 0x20 || c > 0x7e; }))
            return {};
        entries.emplace_back(value);
        text.remove_prefix(end + 1);
    }
    return entries;
}

bool Profile::has_compatible(std::string_view token) const noexcept {
    return !token.empty() && std::ranges::find(compatible, token) != compatible.end();
}

void detail::read_cache(Profile& p, const fs::path& root, long (*query)(int),
                        CacheGeometry* geometry) {
    if (geometry) *geometry = {};
    const auto count = [](const fs::path& file) -> std::size_t {
        const auto value = number(read_line(file));
        return value && *value <= SIZE_MAX ? static_cast<std::size_t>(*value) : 0;
    };
    const auto line_size = [&](const fs::path& path) {
        const auto bytes = count(path / "coherency_line_size");
        return std::has_single_bit(bytes) ? bytes : 0;
    };
    auto record = [](std::size_t& bytes, CacheSource& source, std::size_t value) {
        if (!value) return;
        bytes = value;
        source = CacheSource::sysfs;
    };
    std::error_code ec;
    bool seen_l1 = false;
    for (fs::directory_iterator it(root, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        const auto& path = it->path();
        if (!path.filename().native().starts_with("index")) continue;
        const auto type = read_line(path / "type");
        if (type != "Data" && type != "Unified") continue;
        const auto level = read_line(path / "level");
        const auto size = cache_size(read_line(path / "size"));
        if (level == "1") {
            const auto line = line_size(path);
            record(p.l1d_bytes, p.l1d_source, size);
            record(p.line_bytes, p.line_source, line);
            if (geometry) {
                const auto sets = count(path / "number_of_sets");
                const auto ways = count(path / "ways_of_associativity");
                // Never combine unrelated entries or multiply untrusted
                // sizes. The simple set model needs one line per partition.
                const auto partitions = read_line(path / "physical_line_partition");
                if (!seen_l1 && line && sets && ways && size && size % line == 0 &&
                    size / line % ways == 0 && size / line / ways == sets &&
                    (partitions.empty() || partitions == "1")) {
                    geometry->l1d_sets = sets;
                    geometry->l1d_ways = ways;
                    geometry->l1d_geometry_source = CacheSource::sysfs;
                } else {
                    geometry->l1d_sets = geometry->l1d_ways = 0;
                    geometry->l1d_geometry_source = CacheSource::unknown;
                }
                seen_l1 = true;
            }
        } else if (level == "2") {
            record(p.l2_bytes, p.l2_source, size);
            if (geometry) geometry->l2_line_bytes = line_size(path);
        } else if (level == "3") {
            record(p.l3_bytes, p.l3_source, size);
            if (geometry) geometry->l3_line_bytes = line_size(path);
        }
    }
    [[maybe_unused]] auto fallback = [&](std::size_t& bytes, CacheSource& source, int key) {
        if (bytes) return;
        const long value = query(key);
        if (value <= 0) return;
        bytes = static_cast<std::size_t>(value);
        source = CacheSource::sysconf;
    };
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
    fallback(p.line_bytes, p.line_source, _SC_LEVEL1_DCACHE_LINESIZE);
#endif
#ifdef _SC_LEVEL1_DCACHE_SIZE
    fallback(p.l1d_bytes, p.l1d_source, _SC_LEVEL1_DCACHE_SIZE);
#endif
#ifdef _SC_LEVEL2_CACHE_SIZE
    fallback(p.l2_bytes, p.l2_source, _SC_LEVEL2_CACHE_SIZE);
#endif
#ifdef _SC_LEVEL3_CACHE_SIZE
    fallback(p.l3_bytes, p.l3_source, _SC_LEVEL3_CACHE_SIZE);
#endif
    if (!geometry) return;
    if (std::has_single_bit(p.line_bytes)) geometry->l1d_line_bytes = p.line_bytes;
#ifdef _SC_LEVEL1_DCACHE_ASSOC
    // Derive sets from sysconf only when all three values come from
    // sysconf. A guest may report different topology in the two interfaces.
    if (!seen_l1 && p.l1d_source == CacheSource::sysconf && p.line_source == CacheSource::sysconf &&
        geometry->l1d_line_bytes && p.l1d_bytes % p.line_bytes == 0) {
        const auto assoc = query(_SC_LEVEL1_DCACHE_ASSOC);
        const auto lines = p.l1d_bytes / p.line_bytes;
        if (assoc > 0 && lines && lines % static_cast<std::size_t>(assoc) == 0) {
            geometry->l1d_ways = static_cast<std::size_t>(assoc);
            geometry->l1d_sets = lines / geometry->l1d_ways;
            geometry->l1d_geometry_source = CacheSource::sysconf;
        }
    }
#endif
}

namespace {
// mountinfo escapes spaces, tabs, newlines and backslashes in both paths.
fs::path mount_path(string_view text) {
    std::string result;
    while (!text.empty()) {
        if (text.starts_with('\\')) {
            auto code = text.substr(1, 3);
            if (code == "040") result += ' ';
            else if (code == "011") result += '\t';
            else if (code == "012") result += '\n';
            else if (code == "134") result += '\\';
            else return {};
            text.remove_prefix(4);
        } else {
            result += text.front();
            text.remove_prefix(1);
        }
    }
    return result;
}

void read_caps(Profile& p, const fs::path& dir) {
    const auto memory = number(read_line(dir / "memory.max"));
    if (memory && (!p.memory_limit || memory < p.memory_limit)) p.memory_limit = memory;

    std::istringstream cpu(read_line(dir / "cpu.max"));
    std::string quota, period, extra;
    if (!(cpu >> quota >> period) || (cpu >> extra)) return;
    const auto us = number(quota);
    const auto window = number(period);
    if (us && *us && window && *window) {
        double limit = static_cast<double>(*us) / *window;
        if (!p.cpu_quota || limit < *p.cpu_quota) p.cpu_quota = limit;
    }
}
}  // namespace

void detail::read_cgroup_limits(Profile& p, std::istream& membership, std::istream& mountinfo,
                                int watch_fd) {
    std::string line;
    fs::path group;
    while (std::getline(membership, line)) {
        if (line.starts_with("0::")) {
            group = line.substr(3);
            break;
        }
    }
    if (!group.is_absolute() || group != group.lexically_normal()) return;
    while (std::getline(mountinfo, line)) {
        if (line.find(" - cgroup2 ") == line.npos) continue;
        std::istringstream fields(line);
        std::string skip, root, mount;
        if (!(fields >> skip >> skip >> skip >> root >> mount)) continue;
        const auto base = mount_path(root);
        const auto point = mount_path(mount);
        if (!base.is_absolute() || !point.is_absolute()) continue;
        const auto relative = group.lexically_relative(base);
        if (relative.empty() || *relative.begin() == "..") continue;
        // A bind mount can expose only a subtree. Stop at this mount's root
        // and consider all matching mounts in case another shows more parents.
        auto dir = relative == "." ? point : point / relative;
        for (;;) {
            if (watch_fd >= 0) {
                // Limit files may be absent at the root or in a delegated group.
                for (const auto* file : {"cpu.max", "memory.max"})
                    inotify_add_watch(watch_fd, (dir / file).c_str(),
                                      IN_MODIFY | IN_DELETE_SELF | IN_MOVE_SELF);
            }
            read_caps(p, dir);
            if (dir == point || dir == dir.root_path()) break;
            dir = dir.parent_path();
        }
    }
}

std::size_t Profile::worker_limit() const noexcept {
    const auto count = std::max<std::size_t>(1, cpus.size());
    if (!cpu_quota || !(*cpu_quota < count)) return count;
    if (*cpu_quota <= 1) return 1;
    return static_cast<std::size_t>(std::ceil(*cpu_quota));
}

namespace {
fs::path cpu_cache(int cpu) {
    return "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache";
}

Profile detect_impl(CacheGeometry* geometry) {
    Profile p;
    read_isa(p);
    std::ifstream compatible("/sys/firmware/devicetree/base/compatible", std::ios::binary);
    if (!compatible) compatible.open("/proc/device-tree/compatible", std::ios::binary);
    if (compatible) p.compatible = detail::read_compatible(compatible);
    p.cpus = task::allowed_cpus();
    if (const auto rt = number(read_line("/sys/kernel/realtime")); rt && *rt <= 1)
        p.realtime_kernel = *rt == 1;
    std::error_code ec;
    for (fs::directory_iterator it("/sys/devices/system/node", ec), end;
         !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (!name.starts_with("node")) continue;
        const auto id = number(string_view(name).substr(4));
        if (!id || *id > INT_MAX) continue;
        NumaNode node{static_cast<int>(*id), {}};
        for (auto cpu : p.cpus) {
            std::error_code error;
            if (fs::exists(it->path() / ("cpu" + std::to_string(cpu)), error))
                node.cpus.push_back(cpu);
        }
        if (!node.cpus.empty()) p.numa_nodes.push_back(std::move(node));
    }
    std::ranges::sort(p.numa_nodes, {}, &NumaNode::id);
    if (!p.cpus.empty()) {
        if (p.model.empty()) p.model = model_name(p.cpus.front());
        detail::read_cache(p, cpu_cache(p.cpus.front()), sysconf, geometry);
    }
    const auto pages = sysconf(_SC_PHYS_PAGES);
    const auto unit = sysconf(_SC_PAGESIZE);
    if (pages > 0 && unit > 0 &&
        static_cast<uint64_t>(pages) <= std::numeric_limits<uint64_t>::max() / unit)
        p.physical_memory = static_cast<uint64_t>(pages) * unit;
    std::ifstream membership("/proc/thread-self/cgroup");
    if (!membership) membership.open("/proc/self/cgroup");
    std::ifstream mounts("/proc/self/mountinfo");
    detail::read_cgroup_limits(p, membership, mounts);
    return p;
}
} // namespace

Profile detect() { return detect_impl(nullptr); }

Profile detect(CacheGeometry& geometry) {
    geometry = {};
    return detect_impl(&geometry);
}

CacheGeometry cache_geometry(const Profile& p) {
    if (p.cpus.empty() || p.cpus.front() < 0) return {};
    Profile actual;
    CacheGeometry geometry;
    detail::read_cache(actual, cpu_cache(p.cpus.front()), sysconf, &geometry);
    if (actual.line_bytes != p.line_bytes || actual.l1d_bytes != p.l1d_bytes ||
        actual.l2_bytes != p.l2_bytes || actual.l3_bytes != p.l3_bytes) return {};
    return geometry;
}

std::vector<CoreGroup> detail::read_core_groups(const Profile& p, const fs::path& root) {
    std::map<std::array<int, 3>, std::vector<int>> by_core;
    for (const auto cpu : p.cpus) {
        if (cpu < 0) return {};
        const auto path = root / ("cpu" + std::to_string(cpu)) / "topology";
        const auto package = number(read_line(path / "physical_package_id"));
        const auto core = number(read_line(path / "core_id"));
        if (!package || *package > INT_MAX || !core || *core > INT_MAX) return {};
        const auto text = read_line(path / "die_id");
        const auto die = number(text);
        if (!text.empty() && text != "-1" && (!die || *die > INT_MAX)) return {};
        by_core[{static_cast<int>(*package), die ? static_cast<int>(*die) : -1,
                 static_cast<int>(*core)}].push_back(cpu);
    }
    std::vector<CoreGroup> groups;
    groups.reserve(by_core.size());
    for (auto& [ids, cpus] : by_core)
        groups.push_back({ids[0], ids[1], ids[2], std::move(cpus)});
    return groups;
}

std::vector<CoreGroup> core_groups(const Profile& p) {
    return detail::read_core_groups(p, "/sys/devices/system/cpu");
}

}  // namespace axon::hardware
