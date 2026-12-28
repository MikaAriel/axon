#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

namespace axon::adaptive::activity {

// One opt-in diagnostic capture per isolated process. CUPTI owns a separate
// timestamp domain. Neither absolute values nor host-clock offsets are assumed.
enum class Kind : std::uint8_t { runtime, driver, copy, kernel, external };
struct Record {
    Kind kind{};
    std::uint32_t correlation{}, runtime_correlation{}, callback{}, direction{};
    std::uint32_t device{}, stream{};
    std::uint64_t begin_ns{}, end_ns{}, bytes{}, operation{};
};
inline constexpr std::size_t capacity = 4096;

enum class Status { inactive, denied, unavailable, mismatch, busy, error, active, finished };
struct Report {
    Status status{};
    std::uint32_t sdk_version{}, loaded_version{};
    std::size_t captured{}, overflow{}, vendor_dropped{}, refused_buffers{}, invalid{}, errors{};
    bool complete() const noexcept {
        return status == Status::finished && captured && !overflow && !vendor_dropped &&
               !refused_buffers && !invalid && !errors;
    }
};

// Memcpy has separate driver and runtime identifiers. Kernel records may use
// either. An external operation is joined via its API record on the calling thread.
constexpr bool linked(const Record& api, const Record& activity) noexcept {
    if ((api.kind != Kind::runtime && api.kind != Kind::driver) || !api.correlation) return false;
    switch (activity.kind) {
        case Kind::copy:
            return api.correlation == (api.kind == Kind::runtime ? activity.runtime_correlation
                                                                 : activity.correlation);
        case Kind::kernel:
        case Kind::external:
            return api.correlation == activity.correlation;
        default: return false;
    }
}

bool compiled() noexcept;
// No other profiler, CUPTI client, or unrelated CUDA user in this process.
[[nodiscard]] Status start(bool exclusive) noexcept;
// push/pop must be paired on the same submission thread before stop().
// Use opaque operation IDs. Never supply addresses or data-derived IDs.
[[nodiscard]] bool push(std::uint64_t operation) noexcept;
[[nodiscard]] bool pop(std::uint64_t expected) noexcept;
// Finish all streams and stop all producers before stop(). Single owner only.
[[nodiscard]] Report stop() noexcept;
[[nodiscard]] std::span<const Record> records() noexcept;

} // namespace axon::adaptive::activity
