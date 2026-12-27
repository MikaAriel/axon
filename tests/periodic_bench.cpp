// Default to the historical 256x256 GEMV every 1ms. Keep all scheduled
// releases in the denominator, even when a wake-up crosses several periods.
// --origin-ns and the absolute timestamps use this Linux system's CLOCK_MONOTONIC.
#include <axon/runtime.hpp>
#include <axon/task/periodic.hpp>
#include <axon/task/slot_worker.hpp>
#include "periodic_allocations.hpp"

#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace axon;
using namespace std::chrono_literals;
using Clock = axon::clock;
using Tick = Clock::time_point;
using Worker = task::SlotWorker<unsigned, unsigned>;

void require(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}

struct Options {
    int cpu{-1}, worker{-1}, priority{};
    unsigned iterations{1000}, guard_us{};
    unsigned gemm{}, precision{32}, period_us{1000};
    bool lock{}, strict{}, require_rt{}, slot{}, samples{};
    std::optional<Tick> origin;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--lock") o.lock = true;
        else if (arg == "--slot") o.slot = true;
        else if (arg == "--strict") o.strict = true;
        else if (arg == "--require-rt") o.require_rt = true;
        else if (arg == "--samples") o.samples = true;
        else {
            require(++i < argc, "missing option value");
            std::string_view value(argv[i]);
            if (arg == "--origin-ns") {
                std::int64_t start{};
                auto [end, error] = std::from_chars(value.begin(), value.end(), start);
                require(!o.origin && error == std::errc{} && end == value.end() && start > 0,
                        "expected one positive CLOCK_MONOTONIC timestamp in nanoseconds");
                o.origin = Tick{std::chrono::nanoseconds{start}};
                continue;
            }
            int num{};
            auto [ptr, ec] = std::from_chars(value.begin(), value.end(), num);
            require(ec == std::errc{} && ptr == value.end() && num >= 0, "expected nonnegative integer");
            if (arg == "--cpu") o.cpu = num;
            else if (arg == "--worker-cpu") o.worker = num;
            else if (arg == "--fifo") {
                require(num > 0, "FIFO priority must be positive");
                o.priority = num;
            } else if (arg == "--guard-us") o.guard_us = num;
            else if (arg == "--iterations") o.iterations = num;
            else if (arg == "--period-us") o.period_us = num;
            else if (arg == "--precision") o.precision = num;
            else if (arg == "--gemm") {
                require(num == 16 || num == 32 || num == 64, "GEMM size must be 16, 32 or 64");
                o.gemm = num;
            }
            else throw std::invalid_argument("unknown option");
        }
    }
    const auto cpus = task::allowed_cpus();
    require(!cpus.empty(), "no allowed CPU");
    if (o.cpu < 0) o.cpu = cpus.front();
    if (o.slot && o.worker < 0)
        for (int cpu : cpus) if (cpu != o.cpu) { o.worker = cpu; break; }
    require(o.cpu != o.worker, "select different producer and worker CPUs");
    require(o.iterations && o.iterations <= 1800000, "iterations must be in 1..1800000");
    require(o.period_us <= 1000000 && o.guard_us < o.period_us,
            "period must be in 1..1000000 us and longer than guard");
    require(o.precision == 32 || (o.gemm && o.precision == 64), "expected 32 or 64 bit GEMM");
    require(o.gemm || o.period_us == 1000, "historical GEMV uses a fixed 1 ms period");
    return o;
}

std::uint64_t ns(Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

struct Series {
    std::vector<std::uint64_t> data;
    std::size_t count{};
    explicit Series(unsigned capacity) : data(capacity) {}
    void add(std::uint64_t value) { data[count++] = value; }
    void print_raw(const char* key) const {
        std::cout << ",\"" << key << "\":[";
        for (std::size_t i = 0; i < count; ++i)
            std::cout << (i ? "," : "") << data[i];
        std::cout << ']';
    }
    void print(const char* key) {
        std::cout << ",\"" << key << "\":";
        if (!count) { std::cout << "null"; return; }
        data.resize(count);
        std::ranges::sort(data);
        auto percentile = [&](unsigned p) { return data[(count * p + 999) / 1000 - 1]; };
        std::cout << "{\"count\":" << count << ",\"p50\":" << percentile(500)
                  << ",\"p99\":" << percentile(990) << ",\"p999\":" << percentile(999)
                  << ",\"max\":" << data.back() << '}';
    }
};

rusage usage() {
    rusage r{};
    require(::getrusage(RUSAGE_SELF, &r) == 0, "getrusage failed");
    return r;
}

template<class T>
int run(Options o) {
    if (o.slot && o.worker < 0) {
        std::cerr << "slot comparison requires two allowed CPUs\n";
        return 77;
    }
    const auto guard = std::chrono::microseconds(o.guard_us);
    const auto period = std::chrono::microseconds(o.period_us);
    const auto n = o.gemm ? o.gemm : 256u;
    const auto cols = o.gemm ? o.gemm : 1u;
    const task::RealtimeOptions rt{
        .scheduler = o.priority ? task::Scheduler::fifo : task::Scheduler::normal,
        .priority = o.priority, .stack_prefault_bytes = 16384, .require_rt_kernel = o.require_rt};
    task::validate_realtime(rt);
    Runtime runtime({.calibration_budget_bytes = 0, .backend = Parallel::serial, .numeric_only = true});
    runtime.initialize();
    std::vector<T> weights(n*n), input(n*cols), output(n*cols), reference(o.gemm ? n*n : 0);
    if (o.gemm) {
        // Small integers make the independent reference exact for both precisions.
        // Change B[0,0] each period. Only the first output column needs correction.
        for (unsigned i = 0; i < n*n; ++i) {
            weights[i] = int((i*37+3)%17) - 8;
            input[i] = int((i*13+7)%19) - 9;
        }
        input[0] = 0;
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = 0; j < n; ++j)
                for (unsigned k = 0; k < n; ++k)
                    reference[i*n+j] += weights[i*n+k] * input[k*n+j];
    } else for (unsigned i = 0; i < n; ++i) {
        weights[i*n+i] = 2;
        weights[i*n+(i+1)%n] = -1;
        weights[i*n+(i+3)%n] = 1;
        input[i] = int(i%17) - 8;
    }
    const math::MatrixView<T> matrix{weights, n, n}, rhs{input, n, cols};
    auto plan = runtime.prepare_matmul(matrix, rhs, output);
    require(plan.provider() == AXON_NUMERIC_AXON, "periodic benchmark needs the built-in provider");
    auto calculate = [&] { return plan.execute(matrix, rhs, output) == AXON_OK; };
    std::optional<Worker> worker;
    Series resume(o.iterations), release(o.iterations), queue(o.worker >= 0 ? o.iterations : 0),
           service(o.iterations), wall(o.iterations);
    unsigned skipped{}, rejected{}, accepted{}, returned{}, expired{}, late{}, verified{};
    // One byte per scheduled release when enabled. Skipped releases retain S.
    std::string outcomes(o.samples ? o.iterations : 0, 'S');
    unsigned consecutive{}, longest{};
    auto miss = [&](unsigned count) {
        consecutive += count;
        longest = std::max(longest, consecutive);
    };
    rusage before{}, after{};
    Tick origin, measured_end;
    int pinned_cpu{-1};
    std::size_t allocations{};
    auto request = [&](unsigned i, Tick due, Tick deadline, bool sample) {
        input[o.gemm ? 0 : i%n] = int(i%31) - 15;
        std::ranges::fill(output, -999.0f);
        Tick end;
        std::uint64_t service_ns;
        if (worker) {
            auto ticket = worker->try_submit({deadline}, i);
            if (!ticket) {
                require(sample && ticket.error().reason == status::expired, "unexpected slot rejection");
                ++rejected;
                if (o.samples) outcomes[i] = 'R';
                miss(1);
                return;
            }
            if (sample) ++accepted;
            auto done = worker->try_take();
            while (!done) {
                require(done.error() == status::busy && Clock::now() < deadline + 2s, "lost slot completion");
                std::this_thread::yield();
                done = worker->try_take();
            }
            end = Clock::now();
            require(done->ticket == *ticket, "stale completion");
            if (sample) {
                ++returned;
                queue.add(done->queue_ns); // includes expirations before dispatch
            }
            if (!done->outcome) {
                require(sample && done->outcome.error().reason == status::expired, "worker failed");
                ++expired;
                if (o.samples) outcomes[i] = 'E';
                miss(1);
                return;
            }
            require(*done->outcome == i, "wrong result token");
            service_ns = done->service_ns;
        } else {
            const auto start = Clock::now();
            if (start >= deadline) {
                require(sample, "expired during warmup");
                ++rejected;
                if (o.samples) outcomes[i] = 'R';
                miss(1);
                return;
            }
            require(calculate(), "inline calculation failed");
            end = Clock::now();
            service_ns = ns(end - start);
        }
        if (o.gemm) {
            for (unsigned j = 0; j < n*n; ++j) {
                const auto correction = j % n == 0 ? weights[j] * input[0] : T{};
                require(output[j] == reference[j] + correction, "wrong GEMM result");
            }
        } else for (unsigned j = 0; j < n; ++j)
            require(output[j] == 2*input[j]-input[(j+1)%n]+input[(j+3)%n], "wrong GEMV result");
        if (!sample) return;
        ++verified;
        late += end >= deadline;
        if (o.samples) outcomes[i] = end >= deadline ? 'L' : 'O';
        if (end >= deadline) miss(1);
        else consecutive = 0;
        service.add(service_ns);
        wall.add(ns(end - due));
    };

    std::exception_ptr failed;
    auto producer = task::start_thread([&] {
        try {
            // SlotWorker binds its single producer at construction.
            if (o.worker >= 0) {
                worker.emplace(task::SlotOptions{.worker_cpu = o.worker, .realtime = rt},
                    [&](const context&, unsigned token, task::SlotTicket) -> result<unsigned> {
                        if (!calculate()) return std::unexpected(failure{status::internal, delivery::uncertain});
                        return token;
                    });
            }
            // The worker inherits this thread's CPU mask, so narrow it last.
            task::pin_current_thread(o.cpu);
            if (o.lock && ::mlockall(MCL_CURRENT) != 0)
                throw std::system_error(errno, std::generic_category(), "mlockall");
            for (unsigned i = 0; i < 100; ++i) {
                auto now = Clock::now();
                request(i, now, now + 2s, false);
            }
            pinned_cpu = ::sched_getcpu();
            require(pinned_cpu == o.cpu, "producer CPU does not match requested affinity");
            before = usage();
            const auto now = Clock::now();
            origin = o.origin.value_or(now + 3ms);
            require(origin > now && origin - now <= 5s,
                    "--origin-ns must be in the next 5 seconds after warmup");
            task::PeriodicTimer timer(origin, period, guard);
            const auto allocated_before = cpp_allocations.load(std::memory_order_relaxed);
            for (unsigned i = 0; i < o.iterations;) {
                const auto target = timer.next_release();
                const auto tick = timer.wait();
                if (!tick) throw std::system_error(tick.error(), std::generic_category(), "periodic wait");
                resume.add(ns(tick->resumed - (target - guard)));
                // Measure relative to the original release, before skipping.
                release.add(ns(tick->woke - target));
                const auto missed = std::min<std::uint64_t>(o.iterations - i, tick->skipped);
                skipped += missed;
                miss(static_cast<unsigned>(missed));
                i += missed;
                if (i == o.iterations) break;
                request(i++, tick->scheduled, tick->deadline, true);
            }
            measured_end = Clock::now();
            allocations = cpp_allocations.load(std::memory_order_relaxed) - allocated_before;
            after = usage();
        } catch (...) { failed = std::current_exception(); }
    }, std::nullopt, rt);
    producer.join();
    if (failed) std::rethrow_exception(failed);
    require(accepted == returned && (!worker || accepted == verified + expired) &&
            o.iterations == skipped + rejected + expired + verified, "inconsistent accounting");
    const auto missed = skipped + rejected + expired + late;
    auto cpu_us = [](const rusage& r) {
        return (std::int64_t(r.ru_utime.tv_sec) + r.ru_stime.tv_sec)*1000000 +
               r.ru_utime.tv_usec + r.ru_stime.tv_usec;
    };
    std::cout << std::boolalpha << "{\"dispatch\":\"" << (worker ? "slot" : "inline")
              << "\",\"operation\":\"" << (o.gemm ? "gemm" : "gemv")
              << "\",\"precision\":" << o.precision << ",\"size\":" << n
              << ",\"cpp_allocations\":" << allocations
              << ",\"provider\":\"axon\",\"kernel\":\"" << plan.kernel_name()
              << "\",\"cpu\":" << o.cpu << ",\"worker_cpu\":" << o.worker
              << ",\"rt_kernel\":" << task::realtime_kernel() << ",\"fifo_priority\":" << o.priority
              << ",\"lock_current\":" << o.lock << ",\"period_ns\":" << ns(period)
              << ",\"guard_us\":" << o.guard_us << ",\"iterations\":" << o.iterations
              << ",\"skipped_releases\":" << skipped << ",\"expired_before_submission\":" << rejected
              << ",\"accepted_slots\":" << accepted << ",\"returned_slots\":" << returned
              << ",\"expired_before_dispatch\":" << expired << ",\"verified\":" << verified
              << ",\"completed_late\":" << late << ",\"on_time_verified\":" << verified - late
              << ",\"deadline_misses\":" << missed << ",\"elapsed_ns\":" << ns(measured_end - origin)
              << ",\"origin_mono_ns\":" << ns(origin.time_since_epoch())
              << ",\"measured_end_mono_ns\":" << ns(measured_end.time_since_epoch())
              << ",\"pinned_cpu\":" << pinned_cpu
              << ",\"process_cpu_us\":" << cpu_us(after) - cpu_us(before)
              << ",\"voluntary_switches\":" << after.ru_nvcsw - before.ru_nvcsw
              << ",\"involuntary_switches\":" << after.ru_nivcsw - before.ru_nivcsw
              << ",\"minor_faults\":" << after.ru_minflt - before.ru_minflt
              << ",\"major_faults\":" << after.ru_majflt - before.ru_majflt;
    std::cout << ",\"max_consecutive_misses\":" << longest;
    // Series::print sorts in place. Emit chronological evidence before sorting
    // and only after both the timed region and allocation accounting end.
    if (o.samples) {
        std::cout << ",\"samples\":{\"outcomes\":\"" << outcomes << '"';
        resume.print_raw("resume_delay_ns");
        release.print_raw("release_delay_ns");
        queue.print_raw("queue_ns");
        service.print_raw("service_ns");
        wall.print_raw("scheduled_to_completion_ns");
        std::cout << '}';
    }
    resume.print("resume_delay_ns");
    release.print("release_delay_ns");
    queue.print("queue_ns");
    service.print("service_ns");
    wall.print("scheduled_to_completion_ns");
    std::cout << "}\n";
    const bool faults = after.ru_minflt != before.ru_minflt || after.ru_majflt != before.ru_majflt;
    return !verified || (o.strict && (missed || faults || allocations)) ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) try {
    const auto o = parse(argc, argv);
    return o.precision == 64 ? run<double>(o) : run<float>(o);
} catch (const std::exception& error) {
    std::cerr << "axon_periodic_bench: " << error.what() << '\n';
    return 2;
}
