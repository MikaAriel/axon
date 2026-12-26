// Optional delayed second execution of the same pure, deterministic GEMV.
// Each release has one independent result. The deadline covers publication,
// not a subsequent reader's processing. Neither lane waits for the other.
#include <axon/runtime.hpp>
#include <axon/task/first_result.hpp>
#include <axon/task/periodic.hpp>
#include <axon/task/thread.hpp>

#include <sys/mman.h>
#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <thread>
#include <charconv>
#include <chrono>
#include <iostream>
#include <latch>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace axon;
using namespace std::chrono_literals;
using Clock = axon::clock;
using Tick = Clock::time_point;
constexpr auto period = 1ms;
constexpr unsigned n = 256;
struct alignas(64) Output { std::array<float, n> values; };
using Publication = task::FirstResult<Output>;
template<class T> using Table = std::vector<T, memory::BudgetAllocator<T>>;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Options {
    int cpu{-1}, backup{-1}, priority{}, delay{250}, guard{}, count{1000};
    int omit_every{}, budget_mib{32}, window{1024}, collector{-1};
    bool dual{}, lock{}, strict{}, require_rt{}, trace{};
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--backup") o.dual = true;
        else if (arg == "--lock") o.lock = true;
        else if (arg == "--require-rt") o.require_rt = true;
        else if (arg == "--strict") o.strict = true;
        else if (arg == "--trace") o.trace = true;
        else {
            check(++i < argc, "missing argument");
            int value{};
            std::string_view s(argv[i]);
            const auto [end, ec] = std::from_chars(s.begin(), s.end(), value);
            check(ec == std::errc{} && end == s.end() && value >= 0, "expected nonnegative integer");
            if (arg == "--iterations") o.count = value;
            else if (arg == "--cpu") o.cpu = value;
            else if (arg == "--backup-cpu") { o.backup = value; o.dual = true; }
            else if (arg == "--backup-us") { o.delay = value; o.dual = true; }
            else if (arg == "--guard-us") o.guard = value;
            else if (arg == "--omit-primary-every") o.omit_every = value;
            else if (arg == "--collector-cpu") o.collector = value;
            else if (arg == "--window") o.window = value;
            else if (arg == "--budget-mib") o.budget_mib = value;
            else if (arg == "--fifo" && value) o.priority = value;
            else throw std::invalid_argument("invalid option or FIFO priority");
        }
    }
    check(o.count > 0 && o.count <= 1800000, "iterations must be in 1..1800000");
    check(o.guard < 1000 && o.delay < 1000, "guard and delay must be shorter than the period");
    check(o.window > 0, "invalid window");
    o.window = std::min(o.window, o.count);
    check(o.budget_mib > 0 && o.budget_mib <= 2048, "invalid storage budget");
    const auto allowed = task::allowed_cpus();
    check(!allowed.empty(), "no available CPU");
    if (o.cpu < 0) o.cpu = allowed.front();
    if (o.dual && o.backup < 0)
        for (int cpu : allowed) if (cpu != o.cpu) { o.backup = cpu; break; }
    check(o.collector < 0 || (o.collector != o.cpu && o.collector != o.backup),
          "use a separate collector CPU");
    check(o.cpu != o.backup, "backup requires a different CPU");
    return o;
}

std::int64_t ns(Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}

std::int64_t thread_ns() {
    timespec t;
    check(::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0, "thread clock");
    return std::int64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

// Equivalent to the original 100 warmups, then mutating input[i % n] on
// every scheduled release. Independent of which releases a lane skipped.
void generate(std::array<float, n>& x, unsigned i) {
    for (unsigned j = 0; j < n; ++j) {
        if (j <= i) x[j] = int((i - (i-j)%n)%31) - 15;
        else x[j] = j < 100 ? int(j%31) - 15 : int(j%17) - 8;
    }
}

struct Attempt {
    Tick woke{}, start{}, before_publish{}, after_publish{};
    std::int64_t cpu_ns{};
    bool won{};
};

// Half-open cursors. A lane relinquishes all releases < done, including skips.
// The collector checks both cursors before reading, then returns the storage.
// A lagging collector can cause an explicit overrun, never a stale write.
struct alignas(64) Cursor { std::atomic<int> value{}; };
static_assert(std::atomic<int>::is_always_lock_free);

struct Lane {
    Cursor done;
    unsigned exhausted{};
    Table<Output> outputs;
    Table<Attempt> samples;
    std::exception_ptr failure;
    unsigned skipped{}, already_ready{}, expired{}, omitted{}, computed{};
    std::int64_t max_wake_ns{};

    Lane(int count, const std::shared_ptr<memory::MemoryBudget>& budget)
        : outputs(count, memory::BudgetAllocator<Output>(budget)),
          samples(count, memory::BudgetAllocator<Attempt>(budget)) {}

    void loop(const Options& o, bool backup, Tick origin, const NumericPlan& plan,
              math::MatrixView<float> matrix, Table<Publication>& ready,
              const Cursor& retired, std::stop_token stop) {
        const auto delay = std::chrono::microseconds(backup ? o.delay : 0);
        const auto guard = std::chrono::microseconds(backup ? 0 : o.guard);
        task::PeriodicTimer timer(origin + delay, period, guard);
        std::array<float, n> input;
        for (int i = 0; i < o.count; done.value.store(i, std::memory_order_release)) {
            if (stop.stop_requested()) return;
            const auto next = timer.next_release();
            const auto tick = timer.wait();
            if (!tick) throw std::system_error(tick.error(), std::generic_category());
            max_wake_ns = std::max(max_wake_ns, ns(tick->woke - next));
            const auto lost = std::min<std::uint64_t>(o.count - i, tick->skipped);
            skipped += lost;
            i += static_cast<int>(lost);
            if (i == o.count) break;
            const int id = i++;
            if (id - retired.value.load(std::memory_order_acquire) >= o.window) {
                ++exhausted;
                continue;
            }
            const int slot = id % o.window;
            auto& a = samples[slot];
            a.woke = tick->woke;
            if (!backup && o.omit_every && i % o.omit_every == 0) { ++omitted; continue; }
            if (ready[slot].get()) { ++already_ready; continue; }
            generate(input, id);
            auto& out = outputs[slot];
            out.values.fill(-999.f);
            a.start = Clock::now();
            // Both lanes use the original deadline, including after an overrun.
            if (a.start >= tick->deadline - delay) { ++expired; continue; }
            const auto cpu = o.trace ? thread_ns() : 0;
            check(plan.execute(matrix, input, out.values) == AXON_OK, "GEMV failed");
            if (o.trace) a.cpu_ns = thread_ns() - cpu;
            a.before_publish = Clock::now();
            a.won = ready[slot].try_publish(out);
            a.after_publish = Clock::now();
            ++computed;
        }
        check(exhausted + skipped + already_ready + expired + omitted + computed == unsigned(o.count),
              "lane accounting mismatch");
    }

    void print() const {
        std::cout << "{\"skipped\":" << skipped << ",\"exhausted\":" << exhausted
                  << ",\"already_ready\":" << already_ready
                  << ",\"expired\":" << expired << ",\"omitted\":" << omitted
                  << ",\"computed\":" << computed << ",\"max_wake_ns\":" << max_wake_ns << '}';
    }
};

rusage usage() {
    rusage r{};
    check(getrusage(RUSAGE_SELF, &r) == 0, "getrusage");
    return r;
}

std::int64_t cpu_us(const rusage& r) {
    return (std::int64_t(r.ru_utime.tv_sec) + r.ru_stime.tv_sec) * 1000000
           + r.ru_utime.tv_usec + r.ru_stime.tv_usec;
}

void print_attempt(const Attempt& a, Tick due) {
    auto offset = [&](Tick t) { return t == Tick{} ? -1 : ns(t - due); };
    std::cout << "{\"wake\":" << offset(a.woke) << ",\"start\":" << offset(a.start)
              << ",\"pre\":" << offset(a.before_publish) << ",\"post\":" << offset(a.after_publish)
              << ",\"thread_cpu\":" << a.cpu_ns << '}';
}

int run(Options o) {
    if (o.dual && o.backup < 0) return 77;
    const task::RealtimeOptions rt{
        .scheduler = o.priority ? task::Scheduler::fifo : task::Scheduler::normal,
        .priority = o.priority, .stack_prefault_bytes = 16384, .require_rt_kernel = o.require_rt};
    task::validate_realtime(rt);
    auto budget = std::make_shared<memory::MemoryBudget>(std::size_t(o.budget_mib) << 20);
    Lane primary(o.window, budget), backup(o.dual ? o.window : 0, budget);
    Cursor retired;
    Table<Publication> ready(o.window, memory::BudgetAllocator<Publication>(budget));
    Table<std::int64_t> delays(o.count, memory::BudgetAllocator<std::int64_t>(budget));
    Runtime runtime({.calibration_budget_bytes = 0, .backend = Parallel::serial, .numeric_only = true});
    runtime.initialize();
    std::vector<float> weights(n*n);
    for (unsigned j = 0; j < n; ++j) {
        weights[j*n+j] = 2;
        weights[j*n+(j+1)%n] = -1;
        weights[j*n+(j+3)%n] = 1;
    }
    const math::MatrixView<float> matrix{weights,n,n};
    std::array<float,n> x{};
    Output y{};
    const auto plan = runtime.prepare_gemv(matrix, x, y.values);
    Tick origin{};
    std::latch warmed(o.dual ? 2 : 1), start(1);
    auto launch = [&](Lane& lane, int cpu, bool second) {
        return task::start_thread([&, second](std::stop_token stop) {
            try {
                std::array<float,n> input{};
                Output out{};
                for (int i = 0; i < 100; ++i) {
                    generate(input, i);
                    check(plan.execute(matrix, input, out.values) == AXON_OK, "warmup failed");
                }
                if (o.trace) (void)thread_ns();
            } catch (...) { lane.failure = std::current_exception(); }
            warmed.count_down();
            start.wait();
            if (origin != Tick{} && !lane.failure) {
                try { lane.loop(o, second, origin, plan, matrix, ready, retired, stop); }
                catch (...) { lane.failure = std::current_exception(); }
            }
            lane.done.value.store(o.count, std::memory_order_release);
        }, cpu, rt);
    };
    auto first = launch(primary, o.cpu, false);
    std::jthread second;
    rusage before;
    std::int64_t realtime_ns{};
    try {
        if (o.dual) second = launch(backup, o.backup, true);
        warmed.wait();
        if (o.collector >= 0) task::pin_current_thread(o.collector);
        if (o.lock && mlockall(MCL_CURRENT))
            throw std::system_error(errno, std::generic_category(), "mlockall");
        before = usage();
        realtime_ns = ns(std::chrono::system_clock::now().time_since_epoch());
        origin = Clock::now() + 5ms;
    } catch (...) { start.count_down(); throw; }
    unsigned published{}, late{}, straddled{}, backup_wins{}, backup_on_time{}, duplicates{}, events{};
    struct Event { int id; bool on_time; Attempt primary, backup; };
    std::array<Event, 128> log{};
    start.count_down();
    for (int i = 0; i < o.count; ++i) {
        while (primary.done.value.load(std::memory_order_acquire) <= i ||
               (o.dual && backup.done.value.load(std::memory_order_acquire) <= i))
            std::this_thread::sleep_for(2ms);
        const int slot = i % o.window;
        // Reconstruct the input independently, including skipped releases.
        if (!i) for (unsigned j = 0; j < n; ++j)
            x[j] = j < 100 ? int(j%31) - 15 : int(j%17) - 8;
        x[i%n] = int(i%31) - 15;
        const auto* winner = ready[slot].get();
        const auto& a = primary.samples[slot];
        const Attempt absent{};
        const auto& b = o.dual ? backup.samples[slot] : absent;
        check(int(a.won) + int(b.won) == int(winner != nullptr), "invalid winner count");
        auto verify = [&](const Lane& lane, const Attempt& sample) {
            if (sample.after_publish == Tick{}) return;
            const auto& result = lane.outputs[slot];
            check(winner && (winner == &result) == sample.won, "incorrect published address");
            for (unsigned j = 0; j < n; ++j)
                check(result.values[j] == 2*x[j]-x[(j+1)%n]+x[(j+3)%n], "incorrect vector");
        };
        verify(primary, a);
        if (o.dual) verify(backup, b);
        duplicates += a.after_publish != Tick{} && b.after_publish != Tick{};
        const auto due = origin + i * period;
        const auto& w = b.won ? b : a;
        const bool on_time = winner && w.after_publish < due + period;
        if (winner) {
            delays[published++] = ns(w.after_publish - due);
            late += !on_time;
            straddled += !on_time && w.before_publish < due + period;
            backup_wins += b.won;
            backup_on_time += on_time && b.won;
        }
        if (o.trace && (!on_time || b.won)) {
            if (events < log.size()) log[events] = Event{i, on_time, a, b};
            ++events;
        }
        primary.samples[slot] = {};
        if (o.dual) backup.samples[slot] = {};
        std::destroy_at(&ready[slot]);
        std::construct_at(&ready[slot]);
        retired.value.store(i+1, std::memory_order_release);
    }
    first.join();
    if (second.joinable()) second.join();
    const auto after = usage();
    if (primary.failure) std::rethrow_exception(primary.failure);
    if (backup.failure) std::rethrow_exception(backup.failure);
    std::cout << std::boolalpha << "{\"dispatch\":\"" << (o.dual ? "recovery" : "single")
              << "\",\"iterations\":" << o.count << ",\"cpu\":" << o.cpu
              << ",\"backup_cpu\":" << o.backup << ",\"backup_us\":" << (o.dual ? o.delay : 0)
              << ",\"guard_us\":" << o.guard << ",\"omit_primary_every\":" << o.omit_every
              << ",\"rt_kernel\":" << task::realtime_kernel() << ",\"lock_current\":" << o.lock
              << ",\"fifo_priority\":" << o.priority << ",\"period_ns\":" << ns(period)
              << ",\"origin_mono_ns\":" << ns(origin.time_since_epoch())
              << ",\"origin_realtime_estimate_ns\":" << realtime_ns + ns(5ms)
              << ",\"window\":" << o.window << ",\"collector_cpu\":" << o.collector
              << ",\"storage_bytes\":" << budget->stats().peak_bytes
              << ",\"process_cpu_us\":" << cpu_us(after) - cpu_us(before)
              << ",\"minor_faults\":" << after.ru_minflt - before.ru_minflt
              << ",\"major_faults\":" << after.ru_majflt - before.ru_majflt
              << ",\"primary\":";
    primary.print();
    std::cout << ",\"backup\":";
    backup.print();
    std::cout << ",\"trace\":" << o.trace << ",\"events_ns\":[";
    for (unsigned j = 0; j < events && j < log.size(); ++j) {
        const auto& [i, on_time, a, b] = log[j];
        const auto due = origin + i * period;
        if (j) std::cout << ',';
        std::cout << "{\"id\":" << i << ",\"on_time\":" << on_time
                  << ",\"backup_won\":" << b.won << ",\"primary\":";
        print_attempt(a, due);
        std::cout << ",\"backup\":";
        print_attempt(b, due);
        std::cout << '}';
    }
    check(published + duplicates == primary.computed + backup.computed, "inconsistent publications");
    const unsigned missing = unsigned(o.count) - published;
    std::cout << "],\"events_dropped\":" << (events > 128 ? events - 128 : 0)
              << ",\"verified\":" << published << ",\"backup_wins\":" << backup_wins
              << ",\"backup_on_time\":" << backup_on_time << ",\"duplicates\":" << duplicates
              << ",\"unpublished\":" << missing << ",\"published_late\":" << late
              << ",\"publication_straddled_deadline\":" << straddled
              << ",\"on_time_verified\":" << published - late << ",\"deadline_misses\":" << missing + late
              << ",\"scheduled_to_publication_ns\":";
    if (!published) std::cout << "null";
    else {
        delays.resize(published);
        std::ranges::sort(delays);
        auto p = [&](unsigned k) { return delays[(published * k + 999) / 1000 - 1]; };
        std::cout << "{\"p50\":" << p(500) << ",\"p99\":" << p(990)
                  << ",\"p999\":" << p(999) << ",\"max\":" << delays.back() << '}';
    }
    std::cout << "}\n";
    return !published || (o.strict && (missing + late || primary.exhausted || backup.exhausted)) ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) try {
    return run(parse(argc, argv));
} catch (const std::exception& error) {
    std::cerr << "axon_periodic_recovery_bench: " << error.what() << '\n';
    return 2;
}
