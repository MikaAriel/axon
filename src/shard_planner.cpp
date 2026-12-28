#include <axon/shard_planner.hpp>

#include <cmath>
#include <limits>

namespace axon::shard {
namespace {
result<Placement> select(const Descriptor& d, std::span<const Profile> candidates,
                         Input mode, std::size_t exclude) noexcept {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    if (!d.dataset || !d.version || !d.rows || d.first_row > max - d.rows ||
        !d.input_bytes || !d.output_bytes || d.input_bytes > max - d.output_bytes ||
        (mode != Input::resident_only && mode != Input::may_stage))
        return std::unexpected(failure{status::invalid, delivery::not_sent});

    result<Placement> best = std::unexpected(failure{status::unavailable, delivery::not_sent});
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto& p = candidates[i];
        if (i == exclude || !p.trusted || !p.ready || !p.verified.cpu ||
            !std::isfinite(p.ns_per_row) || p.ns_per_row <= 0 ||
            !std::isfinite(p.rtt_ns) || p.rtt_ns < 0 ||
            !std::isfinite(p.bytes_per_second) || p.bytes_per_second <= 0)
            continue;
        const bool hit = p.resident == d;
        if (!hit && mode == Input::resident_only) continue;
        const auto bytes = d.output_bytes + (hit ? 0 : d.input_bytes);
        const double ns = d.rows * p.ns_per_row + (hit ? 1 : 2) * p.rtt_ns +
                          bytes * 1e9 / p.bytes_per_second;
        if (std::isfinite(ns) && (!best || ns < best->estimated_ns))
            best = Placement{i, hit, bytes, ns};
    }
    return best;
}
}  // namespace

result<Placement> choose(const Descriptor& d, std::span<const Profile> candidates, Input mode) noexcept {
    return select(d, candidates, mode, candidates.size());
}

result<Placement> fallback(const Descriptor& d, std::span<const Profile> candidates,
                           std::size_t failed, failure error) noexcept {
    if (error.sent != delivery::not_sent || failed >= candidates.size() ||
        (error.reason != status::busy && error.reason != status::closed &&
         error.reason != status::unavailable))
        return std::unexpected(error);
    return select(d, candidates, Input::may_stage, failed);
}
}  // namespace axon::shard
