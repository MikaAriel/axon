#pragma once

#include "core/result.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace axon::shard {

// The owner binds dataset + version to immutable input. Offsets describe
// independent output rows. Byte counts are payload sizes on the chosen link.
struct Descriptor {
    std::uint64_t dataset{}, version{}, first_row{}, rows{}, input_bytes{}, output_bytes{};
    bool operator==(const Descriptor&) const = default;
};

struct Capabilities {
    bool cpu{}, nccl{}, nixl{}, gpudirect{};
};

// One snapshot per candidate for this shard. Only advertise an authenticated
// route and the resident descriptor actually acknowledged by this worker.
struct Profile {
    bool trusted{}, ready{};
    Capabilities verified{};
    double ns_per_row{}, rtt_ns{}, bytes_per_second{};
    std::optional<Descriptor> resident{};
};

struct Placement {
    std::size_t index{};
    bool resident{};
    std::uint64_t transfer_bytes{};
    double estimated_ns{};
};

enum class Input { resident_only, may_stage };

// CPU only. Optional accelerators never authorize a route or combine memory.
// One round trip for execution, one extra round trip for an upload on a miss.
[[nodiscard]] result<Placement> choose(const Descriptor&, std::span<const Profile>, Input) noexcept;

// A separate selection is permitted only for a transient rejection known to
// precede submission. Preserve the original failure on ambiguous delivery.
[[nodiscard]] result<Placement> fallback(const Descriptor&, std::span<const Profile>,
                                         std::size_t failed, failure) noexcept;

}  // namespace axon::shard
