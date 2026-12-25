#pragma once

#include <sched.h>

#include <cerrno>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace axon::task {
namespace detail {

// The kernel's compiled CPU mask can exceed CPU_SETSIZE even in a small Pod.
inline auto current_mask(std::optional<int> required = {}) {
    auto release = [](cpu_set_t* mask) { CPU_FREE(mask); };
    for (int count = CPU_SETSIZE; ; count *= 2) {
        std::unique_ptr<cpu_set_t, decltype(release)> mask(CPU_ALLOC(count), release);
        if (!mask) throw std::bad_alloc();
        if (sched_getaffinity(0, CPU_ALLOC_SIZE(count), mask.get()) == 0) {
            if (required && (*required < 0 || *required >= count ||
                             !CPU_ISSET_S(*required, CPU_ALLOC_SIZE(count), mask.get())))
                throw std::invalid_argument("CPU " + std::to_string(*required) + " outside thread affinity mask");
            return std::pair{count, std::move(mask)};
        }
        const int error = errno;
        if (error != EINVAL || count > std::numeric_limits<int>::max() / 2)
            throw std::system_error(error, std::generic_category(), "sched_getaffinity");
    }
}

}  // namespace detail

// Linux logical CPU IDs, which need not be contiguous or start at zero.
[[nodiscard]] inline std::vector<int> allowed_cpus() {
    auto [count, mask] = detail::current_mask();
    std::vector<int> cpus;
    for (int i = 0; i < count; ++i)
        if (CPU_ISSET_S(i, CPU_ALLOC_SIZE(count), mask.get())) cpus.push_back(i);
    return cpus;
}

// Narrow only the calling thread's current effective mask. In particular,
// never widen an inherited taskset restriction to the full cgroup cpuset.
inline void pin_current_thread(int cpu) {
    auto [count, mask] = detail::current_mask(cpu);
    const auto size = CPU_ALLOC_SIZE(count);
    CPU_ZERO_S(size, mask.get());
    CPU_SET_S(cpu, size, mask.get());
    if (sched_setaffinity(0, size, mask.get()) != 0)
        throw std::system_error(errno, std::generic_category(), "sched_setaffinity");
    auto [actual_count, actual] = detail::current_mask();
    if (CPU_COUNT_S(CPU_ALLOC_SIZE(actual_count), actual.get()) != 1 ||
        !CPU_ISSET_S(cpu, CPU_ALLOC_SIZE(actual_count), actual.get()))
        throw std::runtime_error("CPU affinity verification failed for CPU " + std::to_string(cpu));
}

// Pin and verify before calling user code. Report startup errors synchronously
// to the creator. After startup, ordinary std::jthread semantics apply.
template<class F>
[[nodiscard]] std::jthread start_thread(F&& fn, std::optional<int> cpu = {}) {
    if (!cpu) return std::jthread(std::forward<F>(fn));
    std::promise<void> ready;
    auto started = ready.get_future();
    std::jthread worker([id = *cpu, ready = std::move(ready),
                         call = std::forward<F>(fn)](std::stop_token stop) mutable {
        try {
            pin_current_thread(id);
        } catch (...) {
            ready.set_exception(std::current_exception());
            return;
        }
        ready.set_value();
        if constexpr (std::is_invocable_v<decltype(call), std::stop_token>)
            std::invoke(std::move(call), std::move(stop));
        else
            std::invoke(std::move(call));
    });
    started.get();
    return worker;
}

}  // namespace axon::task
