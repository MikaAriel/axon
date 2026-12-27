#include <axon/hardware.hpp>
#include <axon/task/thread.hpp>
#include "../src/hardware_detail.hpp"

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <poll.h>
#include <sys/inotify.h>
#include <unistd.h>

#if defined(__arm__) || defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace {
namespace fs = std::filesystem;
using namespace axon::hardware;

void check(bool value, const char* error) {
    if (!value) throw std::runtime_error(error);
}

void test_compatible() {
    using namespace std::string_view_literals;
    auto parse = [](std::string_view property) {
        std::istringstream input{std::string(property)};
        Profile p;
        p.compatible = detail::read_compatible(input);
        return p;
    };
    const auto zero = parse("raspberrypi,model-zero-w\0brcm,bcm2835\0"sv);
    check(zero.compatible.size() == 2 && zero.compatible.front() == "raspberrypi,model-zero-w" &&
          zero.has_compatible("brcm,bcm2835") && !zero.has_compatible("model-zero-w") &&
          !zero.has_compatible("raspberrypi,model-zero"), "invalid compatible token matching");
    const auto other = parse("raspberrypi,model-zero-2-w\0brcm,bcm2837\0"sv);
    check(!other.has_compatible("raspberrypi,model-zero-w"), "matched Zero 2 W as Zero W");
    auto missing = parse("");
    missing.model = "raspberrypi,model-zero-w";
    check(!missing.has_compatible(missing.model), "matched CPU display name as Device Tree");
    for (auto malformed : {"board\0truncated"sv, "board\0\0soc\0"sv, "bad\nentry\0"sv})
        check(parse(malformed).compatible.empty(), "accepted partial Device Tree property");
    check(parse(std::string(4096, 'a') + '\0').compatible.empty(), "accepted oversized property");
}

void test_cache(const fs::path& root) {
    fs::create_directories(root / "index0");
    fs::create_directories(root / "index1");
    fs::create_directories(root / "index2");
    std::ofstream(root / "index0/type") << "Data\n";
    std::ofstream(root / "index0/level") << "1\n";
    std::ofstream(root / "index0/size") << "16K\n";
    std::ofstream(root / "index1/type") << "Instruction\n";
    std::ofstream(root / "index1/level") << "1\n";
    std::ofstream(root / "index1/size") << "64K\n";
    std::ofstream(root / "index1/coherency_line_size") << "128\n";
    std::ofstream(root / "index2/type") << "Unified\n";
    std::ofstream(root / "index2/level") << "2\n";
    std::ofstream(root / "index2/size") << "99999999999999999999M\n";
    Profile p;
    detail::read_cache(p, root, [](int key) -> long {
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
        if (key == _SC_LEVEL1_DCACHE_LINESIZE) return 32;
#endif
#ifdef _SC_LEVEL1_DCACHE_SIZE
        if (key == _SC_LEVEL1_DCACHE_SIZE) throw std::runtime_error("overriding known L1 size");
#endif
#ifdef _SC_LEVEL2_CACHE_SIZE
        if (key == _SC_LEVEL2_CACHE_SIZE) return 0;
#endif
        (void)key;
        return -1;
    });
    check(p.l1d_bytes == 16384 && cache_source(p.l1d_source) == "sysfs", "wrong sysfs L1D");
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
    check(p.line_bytes == 32 && cache_source(p.line_source) == "sysconf", "missing line fallback");
#endif
    check(!p.l2_bytes && !p.l3_bytes && cache_source(p.l2_source) == "unknown" &&
          cache_source(p.l3_source) == "unknown", "reported invalid cache sizes");
    Profile absent;
    detail::read_cache(absent, root / "missing", [](int) -> long { return -1; });
    check(!absent.line_bytes && !absent.l1d_bytes && !absent.l2_bytes && !absent.l3_bytes,
          "inferred cache size for unknown hardware");
    CacheGeometry geometry;
    const auto read = [&] {
        Profile hw;
        detail::read_cache(hw, root, [](int) -> long { return -1; }, &geometry);
    };
    std::ofstream(root / "index0/coherency_line_size") << "32\n";
    std::ofstream(root / "index0/number_of_sets") << "128\n";
    std::ofstream(root / "index0/ways_of_associativity") << "4\n";
    std::ofstream(root / "index2/coherency_line_size") << "64\n";
    fs::create_directories(root / "index3");
    std::ofstream(root / "index3/type") << "Unified\n";
    std::ofstream(root / "index3/level") << "3\n";
    std::ofstream(root / "index3/coherency_line_size") << "128\n";
    read();
    check(geometry.l1d_sets == 128 && geometry.l1d_ways == 4 &&
          geometry.l1d_line_bytes == 32 && geometry.l2_line_bytes == 64 &&
          geometry.l3_line_bytes == 128 && geometry.l1d_geometry_source == CacheSource::sysfs,
          "lost cache geometry or blended cache levels");
    for (auto ways : {"", "0", "-1", "8", "18446744073709551615", "4K"}) {
        std::ofstream(root / "index0/ways_of_associativity") << ways << '\n';
        read();
        check(!geometry.l1d_sets && !geometry.l1d_ways &&
              geometry.l1d_geometry_source == CacheSource::unknown, "accepted inconsistent cache metadata");
    }
    std::ofstream(root / "index0/ways_of_associativity") << "4\n";
    std::ofstream(root / "index0/physical_line_partition") << "2\n";
    read();
    check(!geometry.l1d_sets && !geometry.l1d_ways, "treated partitioned cache as simple");
    std::ofstream(root / "index0/physical_line_partition") << "1\n";
    read();
    check(geometry.l1d_sets == 128 && geometry.l1d_ways == 4, "valid single partition rejected");
    detail::read_cache(absent, root / "missing", [](int) -> long { return -1; }, &geometry);
    check(!geometry.l1d_sets && !geometry.l1d_ways && !geometry.l1d_line_bytes &&
          !geometry.l2_line_bytes && !geometry.l3_line_bytes, "reused stale geometry");
#if defined(_SC_LEVEL1_DCACHE_SIZE) && defined(_SC_LEVEL1_DCACHE_LINESIZE) && defined(_SC_LEVEL1_DCACHE_ASSOC)
    detail::read_cache(absent, root / "missing", [](int key) -> long {
        if (key == _SC_LEVEL1_DCACHE_SIZE) return 49152;
        if (key == _SC_LEVEL1_DCACHE_LINESIZE) return 64;
        if (key == _SC_LEVEL1_DCACHE_ASSOC) return 12;
        return -1;
    }, &geometry);
    check(geometry.l1d_sets == 64 && geometry.l1d_ways == 12 &&
          geometry.l1d_geometry_source == CacheSource::sysconf, "invalid fallback cache geometry");
#endif
}

void test_limits() {
    char pattern[] = "/tmp/axon-hardware-XXXXXX";
    check(mkdtemp(pattern), "cannot create fixture");
    const fs::path root(pattern);
    struct Remove {
        fs::path dir;
        ~Remove() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{root};
    test_cache(root / "cache");
    {
        Profile visible;
        visible.cpus = {0, 2, 4, 6};
        for (auto cpu : visible.cpus) {
            const auto topo = root / ("cpu" + std::to_string(cpu)) / "topology";
            fs::create_directories(topo);
            std::ofstream(topo / "physical_package_id") << (cpu == 6 ? 1 : 0);
            std::ofstream(topo / "die_id") << (cpu == 4 ? 1 : 0);
            std::ofstream(topo / "core_id") << 0;
        }
        auto groups = detail::read_core_groups(visible, root);
        check(groups.size() == 3 && groups[0].cpus == std::vector{0, 2} &&
              groups[1].cpus == std::vector{4} && groups[2].cpus == std::vector{6},
              "core groups ignored packages, dies or affinity");
        std::ofstream(root / "cpu2/topology/core_id") << -1;
        check(detail::read_core_groups(visible, root).empty(), "used partial CPU topology");
    }
    const auto mount = root / "v2 mount";
    const auto leaf = mount / "workers" / "current";
    fs::create_directories(leaf);
    std::ofstream(root / "cpu.max") << "1000 100000\n";  // outside the mount
    std::ofstream(mount / "cpu.max") << "150000 100000\n";
    std::ofstream(mount / "memory.max") << "8589934592\n";
    std::ofstream(leaf.parent_path() / "cpu.max") << "max 100000\n";
    std::ofstream(leaf.parent_path() / "memory.max") << "4294967296\n";
    std::ofstream(leaf / "cpu.max") << "80000 40000\n";
    std::ofstream(leaf / "memory.max") << "max\n";
    auto read = [&](std::string group, int watch_fd = -1) {
        std::istringstream membership("4:cpu:/other\n0::" + group + "\n");
        std::istringstream mounts("22 9 0:3 / /v1 ro - cgroup cpu rw\n"
                                  "23 9 0:4 /app " + root.string() +
                                  "/v2\\040mount ro shared:1 - cgroup2 cgroup rw\n");
        Profile p;
        p.cpus = {1, 3, 5};
        detail::read_cgroup_limits(p, membership, mounts, watch_fd);
        return p;
    };
    const std::string group = "/app/workers/current";
    const auto fd = inotify_init1(IN_CLOEXEC | IN_NONBLOCK);
    auto p = read(group, fd);
    check(p.cpu_quota == 1.5 && p.worker_limit() == 2, "missed inherited CPU limit");
    check(p.memory_limit == 4294967296ULL, "missed 64-bit ancestor memory limit");
    check(read("/app").memory_limit == 8589934592ULL, "ignored mount root");
    check(!read("/application").cpu_quota, "matched unrelated subtree");
    check(!read("/app/../workers").memory_limit, "escaped cgroup subtree");

    std::ofstream(leaf / "cpu.max") << "10000 20000\n";
    if (fd >= 0) {
        pollfd changes{fd, POLLIN, 0};
        check(poll(&changes, 1, 100) == 1, "missed CPU quota change");
        close(fd);
    }
    std::ofstream(leaf / "memory.max") << "0\n";
    p = read(group);
    check(p.worker_limit() == 1 && p.memory_limit == 0, "fractional quota or zero memory");
    std::ofstream(mount / "cpu.max") << "max 100000\n";
    std::ofstream(leaf / "cpu.max") << "10000 0\n";
    std::ofstream(leaf / "memory.max") << "-1\n";
    p = read(group);
    check(!p.cpu_quota && p.worker_limit() == 3 && p.memory_limit == 4294967296ULL,
          "invalid values must not override the parent");
    p.cpu_quota = 8;
    check(p.worker_limit() == 3 && Profile{}.worker_limit() == 1, "affinity clamp");
}
}  // namespace

int main() {
    test_compatible();
    test_limits();
    const auto allowed = axon::task::allowed_cpus();
    CacheGeometry geometry;
    const auto p = detect(geometry);
    if (geometry.l1d_sets) {
        const auto reread = cache_geometry(p);
        check(geometry.l1d_sets * geometry.l1d_ways * geometry.l1d_line_bytes == p.l1d_bytes &&
              reread.l1d_sets == geometry.l1d_sets && reread.l1d_ways == geometry.l1d_ways,
              "cache geometry does not match detected CPU");
        auto stale = p;
        stale.l1d_bytes = 0;
        check(!cache_geometry(stale).l1d_sets, "applied geometry to stale cache data");
    }
    check(!p.arch.empty() && !allowed.empty() && p.cpus == allowed, "wrong CPU mask");
    check(!p.machine.empty() && !p.abi.empty() &&
          p.atomic64_lock_free == std::atomic<std::uint64_t>{}.is_lock_free(),
          "wrong machine, ABI or 64-bit atomic status");
    check(p.worker_limit() && p.worker_limit() <= p.cpus.size(), "wrong CPU limit");
#if defined(__i386__) || defined(__x86_64__)
    check(p.avx2 == !!__builtin_cpu_supports("avx2") &&
          p.fma == !!__builtin_cpu_supports("fma") &&
          p.avx512f == !!__builtin_cpu_supports("avx512f") &&
          !p.vfp && !p.neon && !p.sve && !p.sve2, "wrong x86 capabilities");
#elif defined(__aarch64__)
    check(p.arch == "aarch64" && !p.avx2 && p.neon == !!(getauxval(AT_HWCAP) & HWCAP_ASIMD),
          "wrong AArch64 capabilities");
#ifdef HWCAP_SVE
    check(p.sve == !!(getauxval(AT_HWCAP) & HWCAP_SVE), "wrong SVE status");
#endif
#ifdef HWCAP2_SVE2
    check(p.sve2 == (p.sve && (getauxval(AT_HWCAP2) & HWCAP2_SVE2)), "wrong SVE2 status");
#endif
#elif defined(__arm__)
    check(p.arch == "arm" && !p.avx2 && p.neon == !!(getauxval(AT_HWCAP) & HWCAP_NEON) &&
          p.vfp == !!(getauxval(AT_HWCAP) & HWCAP_VFP),
          "wrong arm capabilities");
#if defined(__ARM_PCS_VFP)
    check(p.abi == "eabihf", "wrong ARM hard float ABI");
#elif defined(__ARM_EABI__)
    check(p.abi == "eabi", "wrong ARM base ABI");
#endif
#endif
    Profile restricted;
    auto worker = axon::task::start_thread([&] { restricted = detect(); }, allowed.back());
    worker.join();
    check(restricted.cpus == std::vector{allowed.back()} && restricted.worker_limit() == 1,
          "reused a stale affinity mask");
    check(axon::task::allowed_cpus() == allowed, "changed creator mask");
    std::cout << "PASS " << p.arch << " CPUs " << p.cpus.size() << " AVX2 " << p.avx2
              << " NEON " << p.neon << " SVE " << p.sve << " SVE2 " << p.sve2 << '\n';
}
