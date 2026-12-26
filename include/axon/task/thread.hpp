#pragma once

#include "realtime.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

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

namespace detail {
inline void set_scheduler(const RealtimeOptions& options) {
    const auto policy = scheduler_policy(options.scheduler);
    const sched_param request{options.priority};
    sched_param actual{};
    const auto current = sched_getscheduler(0);
    if (current < 0 || sched_getparam(0, &actual) != 0)
        throw std::system_error(errno, std::generic_category(), "worker scheduler query");
    if (current != policy || actual.sched_priority != request.sched_priority) {
        if (sched_setscheduler(0, policy, &request) != 0)
            throw std::system_error(errno, std::generic_category(), "worker sched_setscheduler");
    }
    if (sched_getparam(0, &actual) != 0)
        throw std::system_error(errno, std::generic_category(), "worker sched_getparam");
    if (sched_getscheduler(0) != policy || actual.sched_priority != options.priority)
        throw std::runtime_error("worker scheduler verification failed");
}

// Scope the lock to this newly created worker. Use a separate frame for
// touching the stack so its space is available again when the handler runs.
class StackPages {
    std::uintptr_t locked_address_{};
    std::size_t locked_bytes_{};
public:
    StackPages() = default;
    StackPages(const StackPages&) = delete;
    StackPages& operator=(const StackPages&) = delete;
    ~StackPages() {
        if (locked_bytes_) ::munlock(reinterpret_cast<void*>(locked_address_), locked_bytes_);
    }

    [[gnu::noinline]] void prepare(const RealtimeOptions& options) {
        const auto bytes = options.stack_prefault_bytes;
        if (!bytes) return;
        const auto page_size = ::sysconf(_SC_PAGESIZE);
        if (page_size <= 0) throw std::runtime_error("unknown page size");
        const auto page = static_cast<std::size_t>(page_size);
        pthread_attr_t attributes;
        if (int rc = pthread_getattr_np(pthread_self(), &attributes))
            throw std::system_error(rc, std::generic_category(), "worker pthread_getattr_np");
        void* stack{};
        std::size_t size{}, guard{};
        auto rc = pthread_attr_getstack(&attributes, &stack, &size);
        if (!rc) rc = pthread_attr_getguardsize(&attributes, &guard);
        pthread_attr_destroy(&attributes);
        if (rc) throw std::system_error(rc, std::generic_category(), "worker stack bounds");
        // Supported Linux x86 and ARM targets have downward-growing stacks.
        // Leave room for the guard, page alignment and calls made from here.
        const auto base = reinterpret_cast<std::uintptr_t>(stack);
        const auto here = reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0));
        if (here <= base || here - base > size || bytes > here - base ||
            guard > here - base - bytes || here - base - bytes - guard < 4 * page)
            throw std::invalid_argument("prefault exceeds available worker stack");
        auto* memory = static_cast<unsigned char*>(__builtin_alloca(bytes));
        volatile unsigned char* touch = memory;
        for (std::size_t i = 0; i < bytes; i += page) touch[i] = 0;
        touch[bytes - 1] = 0;
        if (options.lock_stack) {
            if (::mlock(memory, bytes) != 0)
                throw std::system_error(errno, std::generic_category(), "worker stack mlock");
            locked_address_ = reinterpret_cast<std::uintptr_t>(memory);
            locked_bytes_ = bytes;
        }
    }
};
} // namespace detail

// Pin and verify before calling user code. Report startup errors synchronously
// to the creator. After startup, ordinary std::jthread semantics apply.
template<class F>
[[nodiscard]] std::jthread start_thread(F&& fn, std::optional<int> cpu,
                                       std::optional<RealtimeOptions> realtime) {
    if (realtime) validate_realtime(*realtime);
    if (!cpu && !realtime) return std::jthread(std::forward<F>(fn));
    std::promise<void> ready;
    auto started = ready.get_future();
    std::jthread worker([cpu, realtime, ready = std::move(ready),
                         call = std::forward<F>(fn)](std::stop_token stop) mutable {
        detail::StackPages pages;
        try {
            if (cpu) pin_current_thread(*cpu);
            if (realtime) {
                pages.prepare(*realtime);
                detail::set_scheduler(*realtime);
            }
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

template<class F>
[[nodiscard]] std::jthread start_thread(F&& fn, std::optional<int> cpu = {}) {
    return start_thread(std::forward<F>(fn), cpu, {});
}

}  // namespace axon::task
