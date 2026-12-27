// The producer advances on absolute releases. It never polls until completion.
// One normal-priority worker owns all device accesses, including warmup.
#include <axon/runtime.hpp>
#include <axon/task/periodic.hpp>
#include <axon/task/slot_worker.hpp>
#ifdef AXON_RT_CUDA
#include <axon/cuda_pipeline.hpp>
#endif
#define AXON_PERIODIC_THREAD_ALLOCATIONS
#include "periodic_allocations.hpp"

#include <sys/mman.h>
#include <sys/resource.h>

#include <array>
#include <charconv>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using namespace axon;
using namespace std::chrono_literals;
using Clock = axon::clock;
using Tick = Clock::time_point;
using Us = std::chrono::microseconds;
using Ns = std::chrono::nanoseconds;
constexpr unsigned side = 16;
using Matrix = std::array<float, side * side>;

void require(bool test, const char* msg) {
    if (!test) throw std::runtime_error(msg);
}

struct Options {
    unsigned iterations{1000}, period{1000}, guard{}, freshness{2000}, delay{}, slots{2};
    unsigned collect{};
    int cpu{-1}, worker{-1}, fifo{}, device{-1};
    bool lock{}, require_rt{}, strict{}, required{};
    Tick origin{};
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key(argv[i]);
        if (key == "--lock") o.lock = true;
        else if (key == "--require-rt") o.require_rt = true;
        else if (key == "--strict") o.strict = true;
        else if (key == "--required") o.required = true;
        else {
            require(++i < argc, "missing option value");
            std::string_view value(argv[i]);
            std::int64_t n{};
            auto [end, ec] = std::from_chars(value.data(), value.data()+value.size(), n);
            require(ec == std::errc{} && end == value.data()+value.size() && n >= 0,
                    "expected a nonnegative integer");
            if (key == "--origin-ns") {
                require(n > 0 && o.origin == Tick{}, "invalid origin");
                o.origin = Tick(Ns(n));
                continue;
            }
            require(n <= INT_MAX, "value too large");
            if (key == "--iterations") o.iterations = n;
            else if (key == "--period-us") o.period = n;
            else if (key == "--guard-us") o.guard = n;
            else if (key == "--collect-us") o.collect = n;
            else if (key == "--freshness-us") o.freshness = n;
            else if (key == "--sim-delay-us") o.delay = n;
            else if (key == "--slots") o.slots = n;
            else if (key == "--cpu") o.cpu = n;
            else if (key == "--worker-cpu") o.worker = n;
            else if (key == "--fifo") {
                require(n > 0, "FIFO priority must be positive");
                o.fifo = n;
            }
            else if (key == "--cuda") o.device = n;
            else throw std::invalid_argument("unknown option");
        }
    }
    require(o.iterations && o.iterations <= 1800000 && o.slots && o.slots <= 64, "invalid count");
    require(o.guard < o.period && o.period <= 1000000 && o.freshness && o.freshness <= 10000000,
            "invalid period, guard or freshness");
    require(o.collect < o.period - o.guard, "collection must precede next release guard");
    require(o.delay <= 1000000 && (!o.delay || o.device < 0), "invalid simulated delay");
#ifndef AXON_RT_CUDA
    require(o.device < 0, "CUDA requested in a CPU-only build");
#endif
    auto cpus = task::allowed_cpus();
    require(!cpus.empty(), "no CPU available");
    if (o.cpu == -1) o.cpu = cpus.front();
    if (o.worker == -1) for (int cpu : cpus) if (cpu != o.cpu) { o.worker = cpu; break; }
    require(o.cpu != o.worker, "producer and worker must use different CPUs");
    return o;
}

std::uint64_t ns(Clock::duration d) {
    return std::chrono::duration_cast<Ns>(d).count();
}

struct Series {
    std::vector<std::uint64_t> values;
    unsigned count{};
    explicit Series(unsigned n) : values(n) {}
    void add(std::uint64_t n) { values[count++] = n; }
    void print() {
        values.resize(count);
        std::ranges::sort(values);
        auto percentile = [&](unsigned p) {
            return count ? values[(std::uint64_t(count)*p+999)/1000-1] : 0;
        };
        std::cout << "{\"count\":" << count << ",\"p50\":" << percentile(500)
                  << ",\"p99\":" << percentile(990) << ",\"p999\":" << percentile(999)
                  << ",\"max\":" << percentile(1000) << '}';
    }
};

rusage usage() {
    rusage r{};
    require(::getrusage(RUSAGE_THREAD, &r) == 0, "getrusage");
    return r;
}

std::uint64_t thread_cpu_ns() {
    timespec t{};
    require(::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0, "thread CPU clock");
    return std::uint64_t(t.tv_sec)*1000000000 + t.tv_nsec;
}

struct Request {
    unsigned id{};
    float input{};
    Tick scheduled{};
};
struct Reply {
    Request request;
    task::SlotTicket ticket;
    bool valid;
};
struct Pending {
    task::SlotTicket ticket{};
    Request request{};
    bool active{}, cpu_ok{};
};

using Worker = task::SlotWorker<Request, Reply>;

int run(const Options& o) {
    if (o.worker < 0) return 77;
    const auto rt = task::RealtimeOptions{
        .scheduler = o.fifo ? task::Scheduler::fifo : task::Scheduler::normal,
        .priority = o.fifo, .stack_prefault_bytes = 65536, .lock_stack = o.lock,
        .require_rt_kernel = o.require_rt};
    task::validate_realtime(rt);
    Runtime runtime({.calibration_budget_bytes = 0, .backend = Parallel::serial, .numeric_only = true});
    runtime.initialize();
    Matrix x{}, twice{}, y{};
    for (unsigned i = 0; i < side; ++i) twice[i*side+i] = 2;
    const math::MatrixView<float> a{x, side, side}, b{twice, side, side};
    auto gemm = runtime.prepare_matmul(a, b, y);
    require(gemm.provider() == AXON_NUMERIC_AXON, "CPU GEMM must use built-in provider");
    auto calculate = [&](unsigned id) {
        x[0] = float(id+1);
        require(gemm.execute(a, b, y) == AXON_OK && y[0] == 2*x[0], "CPU GEMM failed");
        for (unsigned j = 1; j < y.size(); ++j) require(y[j] == 0, "wrong CPU result");
    };

    Series latency(o.iterations), age(o.iterations), wake(o.iterations);
    unsigned skipped{}, cpu_late{}, busy{}, expired_submit{}, accepted{}, returned{};
    unsigned expired_dispatch{}, stale{}, late{}, fresh{}, joint{}, service_late{};
    unsigned checks{}, missed_checks{}, collected{}, collected_fresh{}, over_guard{};
    std::uint64_t producer_cpu{}, collect_max{};
    std::uint64_t queue_max{}, service_max{};
    std::size_t allocations{}, slot_bytes{};
    Tick origin{}, measured_end{};
    rusage before{}, after{};
    int worker_cpu{-1}, worker_policy{-1};
    std::exception_ptr error;
    auto producer = task::start_thread([&] {
        try {
            std::array<Pending, 64> pending{};
            Matrix input{}, output{};
#ifdef AXON_RT_CUDA
            std::optional<experimental::CudaGemmPipeline> pipeline;
#endif
            const auto callback = [&](const context&, Request req, task::SlotTicket ticket) -> result<Reply> {
                if (req.id == 0) {
                    worker_cpu = ::sched_getcpu();
                    worker_policy = ::sched_getscheduler(0);
                } else if (o.delay) {
                    std::this_thread::sleep_for(Us(o.delay));
                }
                input[0] = req.input;
                output.fill(-1);
                if (o.device >= 0) {
#ifdef AXON_RT_CUDA
                    if (!pipeline) {
                        using Pipeline = experimental::CudaGemmPipeline;
                        pipeline.emplace(o.device, side, side, side, twice, 1,
                                         Pipeline::required_bytes(side, side, side, 1));
                    }
                    pipeline->run(input, output);
#endif
                } else {
                    for (unsigned j = 0; j < input.size(); ++j) output[j] = input[j]*2;
                }
                bool valid = true;
                for (unsigned j = 0; j < output.size(); ++j)
                    valid &= output[j] == input[j]*2;
                return Reply{req, ticket, valid};
            };
            Worker worker({.slots = o.slots, .worker_cpu = o.worker,
                           .realtime = {.scheduler = task::Scheduler::normal,
                                        .lock_pools = o.lock, .spsc = true, .lock_queue = o.lock}}, callback);
            slot_bytes = worker.reserved_bytes();
            task::pin_current_thread(o.cpu);
            if (o.lock && ::mlockall(MCL_CURRENT) != 0)
                throw std::system_error(errno, std::generic_category(), "mlockall");
            // Initialize helpers outside the measured section, before raising
            // producer priority. A CUDA failure must never select simulation.
            calculate(0);
            const auto limit = Clock::now() + 30s;
            auto warm = worker.try_submit({limit}, Request{0, y[0], {}});
            require(warm.has_value(), "warmup submission");
            for (;;) {
                auto result = worker.try_take();
                if (result) {
                    require(result->ticket == *warm && result->outcome && result->outcome->valid,
                            "worker warmup failed");
                    break;
                }
                require(result.error() == status::busy && Clock::now() < limit, "warmup timeout");
                std::this_thread::sleep_for(100us);
            }
            require(worker_cpu == o.worker && worker_policy == SCHED_OTHER, "worker placement");
            auto take_ready = [&] {
                for (unsigned j = 0; j < o.slots; ++j) {
                    auto item = worker.try_take();
                    if (!item) {
                        require(item.error() == status::busy, "unexpected queue error");
                        break;
                    }
                    auto& p = pending[item->ticket.index];
                    require(p.active && p.ticket == item->ticket, "stale slot ticket");
                    p.active = false;
                    ++returned;
                    queue_max = std::max(queue_max, item->queue_ns);
                    service_max = std::max(service_max, item->service_ns);
                    if (!item->outcome) {
                        require(item->outcome.error().reason == status::expired, "worker execution failed");
                        ++expired_dispatch;
                        continue;
                    }
                    const auto& reply = *item->outcome;
                    require(reply.valid, "incorrect accelerator output");
                    if (reply.ticket != p.ticket || reply.request.id != p.request.id
                        || reply.request.input != p.request.input || reply.request.scheduled != p.request.scheduled) {
                        ++stale;
                        continue;
                    }
                    const auto consumed = Clock::now();
                    age.add(ns(consumed - p.request.scheduled));
                    service_late += item->late;
                    if (consumed >= p.request.scheduled + Us(o.freshness)) ++late;
                    else { ++fresh; joint += p.cpu_ok; }
                }
            };
            task::detail::set_scheduler(rt);
            require(::sched_getcpu() == o.cpu, "producer placement");
            const auto now = Clock::now();
            origin = o.origin == Tick{} ? now+10ms : o.origin;
            require(origin > now && origin-now <= 60s, "origin not in next 60 seconds after warmup");
            const auto period = Us(o.period);
            task::PeriodicTimer timer(origin, period, Us(o.guard));
            const auto initial = cpp_allocations.load(std::memory_order_relaxed);
            const auto cpu_start = thread_cpu_ns();
            before = usage();
            for (unsigned i = 0; i < o.iterations;) {
                auto tick = timer.wait();
                require(tick.has_value(), "periodic wait");
                const auto gap = std::min<std::uint64_t>(tick->skipped, o.iterations-i);
                skipped += gap;
                i += gap;
                if (i == o.iterations) break;
                wake.add(ns(tick->woke - tick->scheduled));
                take_ready();  // Bounded pass. Running requests keep their slots.
                calculate(i);
                const Request request{i+1, y[0], tick->scheduled};
                const auto ticket = worker.try_submit({tick->scheduled + Us(o.freshness)}, request);
                if (ticket) {
                    ++accepted;
                    auto& entry = pending[ticket->index];
                    require(!entry.active, "slot still in use");
                    entry = {*ticket, request, true, false};
                } else if (ticket.error().reason == status::busy) ++busy;
                else if (ticket.error().reason == status::expired) ++expired_submit;
                else throw std::runtime_error("unexpected slot rejection");
                const auto end = Clock::now();
                latency.add(ns(end - tick->scheduled));
                const bool ontime = end < tick->deadline;
                if (ticket) pending[ticket->index].cpu_ok = ontime;
                cpu_late += !ontime;
                // Only an idle producer takes this extra wake. Never wait on
                // the worker, spin for a result or move the absolute release.
                if (o.collect && accepted != returned) {
                    const auto window = timer.wait_checkpoint(*tick, Us(o.collect));
                    require(window.has_value(), "checkpoint wait");
                    if (*window) {
                        ++checks;
                        const auto begin = Clock::now();
                        const auto old_returned = returned, old_fresh = fresh;
                        take_ready();
                        const auto stop = Clock::now();
                        collected += returned - old_returned;
                        collected_fresh += fresh - old_fresh;
                        collect_max = std::max(collect_max, ns(stop - begin));
                        over_guard += stop >= tick->deadline - Us(o.guard);
                    } else ++missed_checks;
                }
                ++i;
            }
            // One final sample at the end of the period. Still running jobs
            // remain missing in this observation, even if later drained.
            if (timer.next_release() == origin + period*o.iterations)
                require(timer.wait().has_value(), "final timer wait");
            take_ready();
            measured_end = Clock::now();
            after = usage();
            producer_cpu = thread_cpu_ns() - cpu_start;
            allocations = cpp_allocations.load(std::memory_order_relaxed) - initial;
            task::detail::set_scheduler({});
            // Pending jobs stay missing in the record. Check their outcomes
            // after the measured interval so a CUDA error cannot go unnoticed.
            const auto finish = Clock::now() + 30s;
            for (unsigned i = returned; i < accepted;) {
                auto item = worker.try_take();
                if (!item) {
                    require(item.error() == status::busy && Clock::now() < finish, "drain timeout");
                    std::this_thread::sleep_for(100us);
                    continue;
                }
                const auto& p = pending[item->ticket.index];
                require(p.active && item->ticket == p.ticket, "bad drain ticket");
                if (item->outcome) {
                    const auto& r = *item->outcome;
                    require(r.valid && r.ticket == p.ticket && r.request.id == p.request.id
                            && r.request.input == p.request.input && r.request.scheduled == p.request.scheduled,
                            "bad drained result");
                } else require(item->outcome.error().reason == status::expired, "drained worker failed");
                ++i;
            }
        } catch (...) { error = std::current_exception(); }
    }, std::nullopt, task::RealtimeOptions{.stack_prefault_bytes = 65536, .lock_stack = o.lock});
    producer.join();
    if (error) std::rethrow_exception(error);
    const auto missing = accepted-returned;
    const auto cpu_ok = o.iterations-skipped-cpu_late;
    require(accepted >= returned && o.iterations == skipped + latency.count
            && o.iterations == skipped + busy + expired_submit + accepted
            && returned == fresh + late + expired_dispatch + stale && joint <= std::min(cpu_ok, fresh),
            "inconsistent release accounting");
    const auto minor = after.ru_minflt-before.ru_minflt, major = after.ru_majflt-before.ru_majflt;
    std::cout << std::boolalpha << "{\"schema\":\"axon.rt-followup.v1\",\"backend\":\""
              << (o.device == -1 ? "simulation" : "cuda") << "\",\"device\":" << o.device
              << ",\"cpu\":" << o.cpu << ",\"worker_cpu\":" << worker_cpu << ",\"worker_normal\":true"
              << ",\"fifo\":" << o.fifo << ",\"lock_current\":" << o.lock
              << ",\"rt_kernel\":" << task::realtime_kernel() << ",\"required\":" << o.required
              << ",\"slots\":" << o.slots << ",\"slot_bytes\":" << slot_bytes
              << ",\"period_us\":" << o.period << ",\"guard_us\":" << o.guard
              << ",\"collect_us\":" << o.collect
              << ",\"checkpoint_checks\":" << checks << ",\"checkpoint_missed\":" << missed_checks
              << ",\"checkpoint_returns\":" << collected << ",\"checkpoint_fresh\":" << collected_fresh
              << ",\"checkpoint_over_guard\":" << over_guard << ",\"max_collect_ns\":" << collect_max
              << ",\"producer_cpu_ns\":" << producer_cpu
              << ",\"freshness_us\":" << o.freshness << ",\"sim_delay_us\":" << o.delay
              << ",\"origin_mono_ns\":" << ns(origin.time_since_epoch())
              << ",\"end_mono_ns\":" << ns(measured_end.time_since_epoch())
              << ",\"scheduled\":" << o.iterations << ",\"skipped\":" << skipped
              << ",\"cpu_late\":" << cpu_late << ",\"cpu_on_time\":" << cpu_ok
              << ",\"busy\":" << busy << ",\"expired_submit\":" << expired_submit
              << ",\"accepted\":" << accepted << ",\"returned\":" << returned
              << ",\"pending\":" << missing << ",\"expired_dispatch\":" << expired_dispatch
              << ",\"stale\":" << stale << ",\"worker_late\":" << late
              << ",\"service_late\":" << service_late << ",\"fresh\":" << fresh
              << ",\"joint_on_time\":" << joint
              << ",\"required_misses\":" << o.iterations-(o.required ? joint : cpu_ok)
              << ",\"producer_cpp_allocations\":" << allocations
              << ",\"producer_minor_faults\":" << minor << ",\"producer_major_faults\":" << major
              << ",\"max_queue_ns\":" << queue_max << ",\"max_service_ns\":" << service_max
              << ",\"release_delay_ns\":";
    wake.print();
    std::cout << ",\"cpu_completion_ns\":";
    latency.print();
    std::cout << ",\"worker_consumption_age_ns\":";
    age.print();
    std::cout << "}\n";
    if (stale || !latency.count) return 1;
    return o.strict && (allocations || minor || major || (o.required ? joint : cpu_ok) != o.iterations) ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) try {
    return run(parse(argc, argv));
} catch (const std::exception& error) {
    std::cerr << "axon_rt_followup_bench: " << error.what() << '\n';
    return 2;
}
