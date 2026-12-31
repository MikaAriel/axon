#pragma once
#include "inference_rt.hpp"
#include "performance_guard.hpp"
#include <chrono>
#include <functional>
#include <iosfwd>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace axon::inference {
enum class Mode { throughput, latency, strict };
// standard preserves the explicit survey API. Only qualify publishes
// independent scheduled evidence. automatic never waits for a full period.
enum class Profiling { standard, automatic, qualify };

struct Goal {
    Shape input{};                     // optional exact shape, zero uses the AXIR declaration
    Mode mode{Mode::latency};
    std::uint64_t latency_ns{}, deadline_ns{}, period_ns{};
    unsigned concurrency{1};           // maximum outstanding tickets, one producer
    unsigned warmup{8}, samples{128};  // per measurement round
    bool async{}, affinity{}, cuda_idle{}, require_split{}, require_rt_kernel{}, background{};
    std::string contention{"solo"};    // change when the external workload changes
    std::filesystem::path profiles{};   // explicit private cache directory
    std::uint64_t max_work{}, max_dma_bytes{}; // optional per-op and per-copy limits
    std::size_t device_bytes{1u<<30}, pinned_bytes{256u<<20}, arena_bytes{1u<<30};
    std::size_t slot_bytes{256u<<20};
    unsigned ttl_seconds{3600};
    // Optional cross-session admission domains for prepared engines.
    std::shared_ptr<ResourcePool> cpu_pool{}, cuda_pool{};
    // Assertions from an external policy. Never force a losing route.
    std::string require_key{}, require_route{};
    // A deadline and period enable fixed arrivals. samples counts individual
    // requests, including a partial last burst. The default background floor
    // requires all scheduled background results inside the observation window.
    unsigned burst{1}, repeats{2};
    std::uint64_t background_period_ns{}, min_background_per_second{};
    unsigned cpu_threads{1}; // total compute thread cap, independent of ticket concurrency
    bool cpu_tiles{true};    // include row-local plans whenever CPU execution is eligible
    bool auto_device{};      // allow CPU at preparation if idle CUDA is unavailable
    std::uint64_t expected_calls{128}; // reuse horizon for setup cost, independent of samples
    std::size_t prepare_arena_bytes{}; // optional combined parity + candidate arena limit
    Profiling profiling{Profiling::standard};
    std::chrono::nanoseconds prepare_budget{std::chrono::seconds(2)}; // cooperative, automatic only
    GuardOptions guard{};
    // Opt in to testing narrow-row and broadcast kernels. Requires an idle
    // CUDA device and fixed-arrival qualification or its verified receipt.
    bool specialized_rows{};
    // Survey additional exact-shape candidates alongside the original controls.
    bool optimize{true};
    [[nodiscard]] bool fixed_arrivals() const noexcept { return deadline_ns && period_ns; }

    // Convenience constructors leave all other settings at their aggregate defaults.
    [[nodiscard]] static Goal for_latency(std::chrono::nanoseconds target) {
        if (target.count() <= 0) throw std::invalid_argument("latency target must be positive");
        return Goal{.latency_ns = static_cast<std::uint64_t>(target.count())};
    }

    struct Schedule {
        std::chrono::nanoseconds period{}, deadline{};
        unsigned concurrency{1}, burst{1};
    };
    [[nodiscard]] static Goal strict_periodic(Schedule schedule) {
        if (schedule.period.count() <= 0 || schedule.deadline.count() <= 0)
            throw std::invalid_argument("strict periodic admission needs a positive period and deadline");
        return Goal{.mode = Mode::strict,
                    .deadline_ns = static_cast<std::uint64_t>(schedule.deadline.count()),
                    .period_ns = static_cast<std::uint64_t>(schedule.period.count()),
                    .concurrency = schedule.concurrency, .burst = schedule.burst};
    }
};

class NotQualified : public std::runtime_error {
    std::string report_;
public:
    NotQualified(std::string reason,std::string report)
        : std::runtime_error(std::move(reason)),report_(std::move(report)) {}
    [[nodiscard]] const std::string& explain() const noexcept { return report_; }
};

class Session {
public:
    // All detection, measurements and I/O happen before returning.
    static Session prepare(const std::filesystem::path& model, std::span<const float> example,
                           Goal goal = {});
    static Session prepare(const std::filesystem::path& model, Goal goal = {});
    // Two distinct packed FP32 inputs, concatenated in a stable order.
    // The canaries bind calibration and profile reuse, not subsequent requests.
    static Session prepare_family(const std::filesystem::path& model,
                                  std::span<const float> canaries, Goal goal = {});
    // CUDA only. Requires cuda_idle and two trusted outputs bound to the
    // AXIR payload. For sample 0, then 1, use the elementwise input
    // (int((i*37+sample*13)%101)-50)/64.f. The outputs are borrowed for
    // preparation only. No CPU reference, CPU route or background lane.
    static Session prepare_cuda_checked(const std::filesystem::path& model, Goal goal,
                                        std::string expected_payload_sha256,
                                        std::span<const float> references);
    ~Session();
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;
    [[nodiscard]] Shape input() const noexcept;
    [[nodiscard]] Shape output() const noexcept;
    // Caller-owned output, allocated outside the request loop.
    [[nodiscard]] std::vector<float> make_output() const {
        return std::vector<float>(output().size());
    }
    [[nodiscard]] bool queued() const noexcept;
    // Borrowed until successful refresh, move assignment or destruction.
    [[nodiscard]] std::string_view profile_key() const noexcept;
    [[nodiscard]] std::string_view selected_route() const noexcept;
    // Synchronous API. Do not interleave with uncollected asynchronous tickets.
    // Waits even for late work. In strict mode discard y on any exception.
    void run(std::span<const float>, std::span<float>);
    [[nodiscard]] result<task::SlotTicket> try_submit(std::span<const float>) noexcept;
    [[nodiscard]] result<task::SlotTicket> try_submit(const context&,std::span<const float>) noexcept;
    // Preserve the original release when a producer wakes up late.
    [[nodiscard]] result<task::SlotTicket> try_submit_at(clock::time_point arrival,
                                                        std::span<const float>) noexcept;
    [[nodiscard]] std::expected<DeadlineCompletion,status> try_take() noexcept;
    // Time delivery through a synchronous application callback. It runs only
    // on a certain successful completion and borrows the values for this call.
    // Return false to reject invalid output. Do not reenter this session.
    // Check delivery_late before acting on the consumed result. As with
    // try_take, a returned lease holds its slot until released.
    template<class Consumer>
        requires std::is_nothrow_invocable_r_v<bool,Consumer&,std::span<const float>>
    [[nodiscard]] std::expected<DeadlineCompletion,status> try_consume(Consumer&& consumer) noexcept {
        auto invoke=[&](std::span<const float> data) noexcept -> bool { return std::invoke(consumer,data); };
        return collect(&invoke,[](void* f,std::span<const float> data) noexcept {
            return (*static_cast<decltype(invoke)*>(f))(data);
        });
    }
    [[nodiscard]] result<void> cancel(task::SlotTicket) noexcept;
    void background(std::span<const float>, std::span<float>);
    // Producer only. Optional background work must spend a credit before
    // dispatch. Mandatory work and inference admission are independent.
    [[nodiscard]] GuardSnapshot performance() const;
    [[nodiscard]] bool try_background_credit() noexcept;
    // At an explicit idle point only. No concurrent callers. Re-evaluate
    // ordinary CPU sessions after sustained degradation, retaining the old
    // engine on failure. Scheduled sessions need new offline evidence.
    [[nodiscard]] bool refresh_if_needed(const std::filesystem::path& model, Goal goal,
                                         std::span<const float> example={});
    // Idle only, outside a deadline. No heavy tracing or file I/O in run/submit.
    [[nodiscard]] std::string explain() const;
    void write_trace(std::ostream&) const;
private:
    using Consume=bool (*)(void*,std::span<const float>) noexcept;
    [[nodiscard]] std::expected<DeadlineCompletion,status> collect(void*,Consume) noexcept;
    [[nodiscard]] result<task::SlotTicket> submit(clock::time_point, const context&,
                                                 std::span<const float>) noexcept;
    struct State;
    explicit Session(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
};
} // namespace axon::inference

namespace axon {
// Simple front end. A device preference never authorizes a GPU by itself.
enum class Device { auto_select, cpu };
struct PrepareOptions {
    Device device{Device::auto_select};
    inference::Mode mode{inference::Mode::latency};
    std::chrono::nanoseconds latency{}, deadline{}, period{};
    unsigned concurrency{1}, burst{1};
    inference::Profiling profiling{inference::Profiling::automatic};
    std::chrono::nanoseconds prepare_budget{std::chrono::seconds(2)};
    bool cuda_idle{};
    std::filesystem::path profiles{};
    std::string contention{"solo"};
    bool optimize{true};
    unsigned cpu_threads{1};
    std::uint64_t expected_calls{128};
    [[nodiscard]] inference::Goal goal() const;
};
[[nodiscard]] inference::Session prepare(const std::filesystem::path&, PrepareOptions = {});
[[nodiscard]] inference::Session prepare(const std::filesystem::path&, std::span<const float> example,
                                         PrepareOptions options);
} // namespace axon
