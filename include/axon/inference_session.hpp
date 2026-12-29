#pragma once
#include "inference_rt.hpp"
#include <iosfwd>

namespace axon::inference {
enum class Mode { throughput, latency, strict };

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
};

class Session {
public:
    // All detection, measurements and I/O happen before returning.
    static Session prepare(const std::filesystem::path& model, std::span<const float> example,
                           Goal goal = {});
    static Session prepare(const std::filesystem::path& model, Goal goal = {});
    ~Session();
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;
    [[nodiscard]] Shape input() const noexcept;
    [[nodiscard]] Shape output() const noexcept;
    [[nodiscard]] bool queued() const noexcept;
    // Synchronous API. Do not interleave with uncollected asynchronous tickets.
    // Waits even for late work. In strict mode discard y on any exception.
    void run(std::span<const float>, std::span<float>);
    [[nodiscard]] result<task::SlotTicket> try_submit(std::span<const float>) noexcept;
    [[nodiscard]] result<task::SlotTicket> try_submit(const context&,std::span<const float>) noexcept;
    [[nodiscard]] std::expected<DeadlineCompletion,status> try_take() noexcept;
    [[nodiscard]] result<void> cancel(task::SlotTicket) noexcept;
    void background(std::span<const float>, std::span<float>);
    // Idle only, outside a deadline. No heavy tracing or file I/O in run/submit.
    [[nodiscard]] std::string explain() const;
    void write_trace(std::ostream&) const;
private:
    struct State;
    explicit Session(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
};
} // namespace axon::inference
