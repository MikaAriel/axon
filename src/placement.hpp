#pragma once

#include <sched.h>
#include <span>

namespace axon::detail {

// Applied only to explicitly placed operations. Never widen an inherited
// affinity mask. The caller can observe restore errors before returning.
class Placement {
    cpu_set_t saved_{};
    bool changed_{};
public:
    Placement() = default;
    Placement(const Placement&) = delete;
    ~Placement() { restore(); }
    bool bind(std::span<const int> cpus) noexcept {
        if (cpus.empty()) return true;
        if (sched_getaffinity(0, sizeof(saved_), &saved_)) return false;
        cpu_set_t requested{};
        for (int cpu : cpus) {
            if (cpu < 0 || cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &saved_)) return false;
            CPU_SET(cpu, &requested);
        }
        if (CPU_EQUAL(&requested, &saved_)) return true;
        if (sched_setaffinity(0, sizeof(requested), &requested)) return false;
        changed_ = true;
        cpu_set_t actual{};
        return !sched_getaffinity(0, sizeof(actual), &actual) && CPU_EQUAL(&requested, &actual);
    }
    bool restore() noexcept {
        if (changed_ && sched_setaffinity(0, sizeof(saved_), &saved_)) return false;
        changed_ = false;
        return true;
    }
};
}
