#pragma once

#include "../inference_session.hpp"
#include "../task/slot_worker.hpp"
#include "path_profile.hpp"
#include "receipt.hpp"
#include "trace.hpp"
#include <functional>

namespace axon::db {

// Small opaque application IDs. No borrowed input or output can escape the
// worker. The application binds the same IDs to immutable data on restart.
struct Cycle {
    std::uint64_t id{}, snapshot{}, state{};
};

enum class CycleState {
    consumed, duplicate, stale, invalid, expired, cancelled, rejected, conflict,
    read_error, inference_error, write_error, consumer_error, uncertain
};

struct CycleResult {
    Cycle request{};
    CycleState state{CycleState::read_error};
    trace::Sample sample{};
    std::uint64_t session_sequence{}, read_queries{}, input_bytes{}, output_bytes{}, payload_bytes{};
    clock::time_point arrival{}, recorded{}, finished{};
    bool committed{}, acknowledged{}, late{};

    // Only a fresh, confirmed consumption counts. For an asynchronous
    // completion also inspect the enclosing slot's late flag.
    [[nodiscard]] bool on_time() const noexcept {
        return state == CycleState::consumed && committed && acknowledged && !late;
    }
};

struct PipelineSpec {
    Pool sink;
    std::filesystem::path model;
    // load fills the complete packed input, with order and version validation.
    // current must check all dependencies, including per-request state. Use
    // immutable snapshots. It is not an atomic guard for concurrent DB writes.
    std::function<bool(Cycle, std::span<float>)> load;
    std::function<bool(Cycle)> current;
    // Validate the complete output and encode a stable request/snapshot ID.
    std::function<ResultRecord(Cycle, std::span<const float>)> encode;
    // Pure verification or idempotent by request ID. No unguarded effects.
    std::function<bool(Cycle, const ResultRecord&)> consume;
    inference::Goal goal{};
    std::vector<float> example{};
    ReceiptLimits limits{};
    std::uint64_t candidate_id{};
};

// Non-secret profile identity for PathKey.model. The full Session key and
// selected route are rechecked independently by the inference planner.
[[nodiscard]] std::uint64_t session_binding(std::string_view key, std::string_view route);

// One ordered DB worker, at most 'slots' outstanding requests. All Session
// preparation and use happen on this worker, including the synchronous path.
// Poll every accepted ticket even after expiry/cancellation. A successful
// submission is neither a durable write nor permission to act on a result.
class InferencePipeline {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit InferencePipeline(PipelineSpec, task::SlotOptions);

public:
    // Explicit offline/manual route. No qualification is implied.
    static InferencePipeline prepare_fixed(PipelineSpec, task::SlotOptions = {});
    // Revalidate a selected route before opening the sink. By default the
    // slot count comes from the profile. Explicit options must match it.
    static InferencePipeline prepare(PipelineSpec, const PathPlan&, const PathKey&,
                                     PathPolicy = {});
    static InferencePipeline prepare(PipelineSpec, const PathPlan&, const PathKey&,
                                     PathPolicy, task::SlotOptions);
    ~InferencePipeline();
    InferencePipeline(InferencePipeline&&) noexcept;
    InferencePipeline& operator=(InferencePipeline&&) noexcept;
    // Blocking convenience calls on the producer. Collect any earlier async
    // tickets first or receive status::busy. A deadline limits admission and
    // flags late work. Always wait for the receipt, even after the deadline.
    // A returned CycleResult can describe a failed cycle. Check on_time().
    [[nodiscard]] result<CycleResult> run(Cycle, clock::duration timeout) noexcept;
    [[nodiscard]] result<CycleResult> run_at(clock::time_point arrival, const context&, Cycle) noexcept;

    [[nodiscard]] result<task::SlotTicket> try_submit_at(clock::time_point arrival,
                                                        const context&, Cycle) noexcept;
    [[nodiscard]] std::expected<task::SlotCompletion<CycleResult>,status> try_take() noexcept;
    [[nodiscard]] result<void> cancel(task::SlotTicket) noexcept;
    [[nodiscard]] GuardSnapshot performance() const;
    [[nodiscard]] bool try_background_credit() noexcept;
    [[nodiscard]] const std::string& explain() const noexcept;
    [[nodiscard]] std::string_view session_key() const noexcept;
    [[nodiscard]] std::string_view session_route() const noexcept;
};
} // namespace axon::db
