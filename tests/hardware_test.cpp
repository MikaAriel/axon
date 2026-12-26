#include <axon/hardware.hpp>
#include <axon/task/thread.hpp>
#include "../src/hardware_detail.hpp"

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

void test_limits() {
    char pattern[] = "/tmp/axon-hardware-XXXXXX";
    check(mkdtemp(pattern), "cannot create fixture");
    const fs::path root(pattern);
    struct Remove {
        fs::path dir;
        ~Remove() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{root};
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
    test_limits();
    const auto allowed = axon::task::allowed_cpus();
    const auto p = detect();
    check(!p.arch.empty() && !allowed.empty() && p.cpus == allowed, "wrong CPU mask");
    check(p.worker_limit() && p.worker_limit() <= p.cpus.size(), "wrong CPU limit");
#if defined(__i386__) || defined(__x86_64__)
    check(p.avx2 == !!__builtin_cpu_supports("avx2") &&
          p.fma == !!__builtin_cpu_supports("fma") &&
          p.avx512f == !!__builtin_cpu_supports("avx512f") &&
          !p.neon && !p.sve && !p.sve2, "wrong x86 capabilities");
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
    check(p.arch == "arm" && !p.avx2 && p.neon == !!(getauxval(AT_HWCAP) & HWCAP_NEON),
          "wrong arm capabilities");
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
