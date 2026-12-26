#include <axon/counters.hpp>

#include <cerrno>
#include <chrono>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace axon::counters {
namespace {
struct Event {
    std::string_view name;
    std::uint32_t type;
    std::uint64_t config;
};

constexpr std::uint64_t l1d_read(unsigned result) {
    return static_cast<unsigned>(PERF_COUNT_HW_CACHE_L1D) |
           (PERF_COUNT_HW_CACHE_OP_READ << 8) | (result << 16);
}

constexpr Event events[] = {
    {"cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
    {"instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
    {"cache-references", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_REFERENCES},
    {"cache-misses", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES},
    {"L1-dcache-loads", PERF_TYPE_HW_CACHE, l1d_read(PERF_COUNT_HW_CACHE_RESULT_ACCESS)},
    {"L1-dcache-load-misses", PERF_TYPE_HW_CACHE, l1d_read(PERF_COUNT_HW_CACHE_RESULT_MISS)},
};

// Independent fds allow partial PMU support and avoid requiring enough
// physical counters to schedule a six-event group simultaneously.
struct Counter {
    int fd = -1;
    int error = 0;
    Counter() = default;
    Counter(const Counter&) = delete;
    Counter& operator=(const Counter&) = delete;
    ~Counter() { if (fd >= 0) close(fd); }

    void open(const Event& event) {
        perf_event_attr attr{};
        attr.type = event.type;
        attr.size = sizeof(attr);
        attr.config = event.config;
        attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        attr.disabled = 1;
        attr.exclude_kernel = 1;
        attr.exclude_hv = 1;
        fd = static_cast<int>(syscall(SYS_perf_event_open, &attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC));
        if (fd < 0) error = errno;
    }

    void control(unsigned long command) {
        if (!error && ioctl(fd, command, 0) < 0) error = errno;
    }

    Reading result(std::string_view name) const {
        if (error) return detail::decode(name, {}, error);
        std::uint64_t words[3];
        ssize_t n;
        do n = read(fd, words, sizeof(words)); while (n < 0 && errno == EINTR);
        if (n < 0) return detail::decode(name, {}, errno);
        if (n != sizeof(words)) return detail::decode(name, {}, EIO);
        return detail::decode(name, words);
    }
};
}  // namespace

Reading detail::decode(std::string_view event, std::span<const std::uint64_t> record,
                       int error) noexcept {
    Reading result{};
    result.event = event;
    if (error) result.error = error;
    else if (record.size() != 3 || record[2] > record[1]) result.error = EIO;
    else {
        result.enabled_ns = record[1];
        result.running_ns = record[2];
        if (result.running_ns) result.raw = record[0];
    }
    return result;
}

std::string_view Reading::status() const noexcept {
    if (event.empty()) return "disabled";
    if (error == EACCES || error == EPERM) return "denied";
    if (error == EOPNOTSUPP || error == ENOSYS || error == ENODEV || error == ENOENT)
        return "unsupported";
    if (error) return "error";
    if (!raw) return "unscheduled";
    return enabled_ns == running_ns ? "counted" : "multiplexed";
}

std::optional<long double> Reading::scaled() const noexcept {
    if (!raw || !running_ns || running_ns > enabled_ns || error) return {};
    return static_cast<long double>(*raw) * enabled_ns / running_ns;
}

Report measure(const std::function<void()>& work, bool collect) {
    using Clock = std::chrono::steady_clock;
    Report report;
    Counter counters[std::size(events)];
    static_assert(std::size(counters) == report.events.size());
    if (collect) {
        for (std::size_t i = 0; i < std::size(events); ++i) counters[i].open(events[i]);
        for (auto& counter : counters) counter.control(PERF_EVENT_IOC_ENABLE);
    }
    const auto start = Clock::now();
    work();
    const auto end = Clock::now();
    if (collect) {
        for (auto& counter : counters) counter.control(PERF_EVENT_IOC_DISABLE);
        for (std::size_t i = 0; i < std::size(events); ++i)
            report.events[i] = counters[i].result(events[i].name);
    }
    report.elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    return report;
}

}  // namespace axon::counters
