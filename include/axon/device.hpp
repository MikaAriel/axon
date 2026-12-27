#pragma once

#include "runtime.hpp"

#include <optional>
#include <string>
#include <string_view>

namespace axon::device {

// All bytes are for packed output. Queue storage, completion handles, numeric
// workspaces and bookkeeping are separate from the frame payload budget.
struct Request {
    NumericOptions operation{};
    Profile profile = Profile::embedded;
    Workload workload = Workload::frames;
    PoolPolicy pool_policy = PoolPolicy::automatic;
    std::optional<unsigned> max_in_flight{};
    unsigned retained_frames{};  // additional leases beyond the active calls
    std::optional<std::size_t> memory_budget{};  // zero explicitly disables frames
    std::optional<unsigned> queue_slots{};
    std::shared_ptr<memory::MemoryBudget> managed_budget{};
    bool compute_on_worker{}; // NumericWorker packs both inputs instead of the output
};

struct Recommendation {
    RuntimeOptions options;
    unsigned max_in_flight{};
    std::size_t frame_payload_bytes{}, request_payload_bytes{}, queue_bytes{}, worker_workspace_bytes{};
    std::string target;  // empty for a generic plan
    std::string reason;
};

// Opt in at startup. The returned options are editable before constructing
// Runtime. No measurements, file I/O, pinning or pool allocation here.
[[nodiscard]] Recommendation recommend(const hardware::Profile&, const Request&);
[[nodiscard]] inline Recommendation recommend(const Request& request) {
    return recommend(hardware::detect(), request);
}

// Matching key for reviewed hints. Never used to authorize an instruction set.
[[nodiscard]] std::string_view runtime_build_id() noexcept;
[[nodiscard]] std::string hardware_key(const hardware::Profile&);
} // namespace axon::device
