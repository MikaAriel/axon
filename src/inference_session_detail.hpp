#pragma once
#include "inference_detail.hpp"
#include "inference_arrivals.hpp"
#include <axon/inference_session.hpp>
#include <array>

namespace axon::inference::detail {
struct Machine {
    hardware::Profile host;
    std::string hardware_key, runtime_build, math_build, recommendation;
    std::string device, driver, topology; // opaque key labels, no raw UUID
    bool preempt_rt{}, sys_nice{}, sched_deadline{}, cuda{};
    int major{}, minor{};
    unsigned sms{}, recommended_depth{};
    std::optional<int> helper_cpu;
    std::size_t free_bytes{};
    std::string cuda_reason;
};
struct Candidate {
    std::string name; // unique ASCII identifier
    Options options;
    unsigned slots{}; // zero direct, else queued
    std::optional<int> worker_cpu;
};
struct Menu {
    std::vector<Candidate> candidates;
    std::vector<std::string> rejected;
};
Machine detect_machine(const Model&,const Goal&,bool cuda_only=false);
std::string host_identity(const Model&);
Menu enumerate(const Model&,const Goal&,const Machine&,bool cuda_only=false);
struct Binding {
    std::string graph; // 64 lowercase hex AXIR digest
    Shape shape;
    std::uint64_t calls{};
    std::string workload, device, driver, abi, topology;
};
struct Saved {
    std::string name;
    bool operator==(const Saved&) const = default;
    std::uint64_t p50_ns{}, p99_ns{}, max_ns{}, misses{}, admission_ns{};
};
// Only published after the complete fixed-arrival validation and final replay.
// No ordinary shortlist file may be treated as an admission receipt.
struct Qualification {
    Saved route;
    std::uint64_t arrivals{}, windows{}, horizon_ns{}, background_min{};
    std::int64_t expires{};
    bool operator==(const Qualification&) const = default;
};
std::optional<Qualification> read_qualification(const Goal&, const std::string&, std::string& reason, clock::time_point limit);
std::int64_t publish_qualification(const Goal&, const std::string&, const Qualification&);
// Per-key nonblocking exclusion for the entire replay, independent of
// the short directory locks around atomic publication.
class QualificationWriter {
    int fd_{-1};
public:
    QualificationWriter(const Goal&,const std::string& key);
    ~QualificationWriter();
    QualificationWriter(const QualificationWriter&)=delete;
    QualificationWriter& operator=(const QualificationWriter&)=delete;
};
std::string workload_key(const Binding&);
std::optional<Saved> read_profile(const std::filesystem::path& root, const std::string& key,
                                  unsigned ttl_seconds, std::string& reason, clock::time_point limit=clock::time_point::max());
void save_profile(const std::filesystem::path& root, const std::string& key, unsigned ttl_seconds,
                  const Saved&, clock::time_point limit=clock::time_point::max());
// The same gate is used for serving and for scheduled calibration. A burst
// spends its credits in its original period. Credits never accumulate.
struct ReleaseGate {
    axon::clock::time_point origin{}, last{};
    unsigned accepted{};
    result<task::SlotTicket> submit(DeadlineService&,const context&,std::span<const float>,
                                    clock::time_point arrival,std::uint64_t period,unsigned burst) noexcept;
};
struct Prepared {
    std::optional<Engine> direct;
    std::unique_ptr<DeadlineService> worker;
    Shape output{};
    std::size_t arena{}, storage{}, prepare_arena{};
    std::uint64_t setup_ns{};
    Prepared(std::span<const std::byte>,const Candidate&,const Goal&,std::uint64_t admission,
             std::optional<std::span<const float>> references=std::nullopt);
    void background(std::span<const float>,std::span<float>);
    std::string diagnostics() const;
};
struct Window {
    std::uint64_t p50{}, p95{}, p99{}, p999{}, maximum{}, misses{}, elapsed{}, setup{}, bulk{}, seen{};
    std::uint64_t horizon{};
    ArrivalStats foreground{}, background{};
    // Accepted foreground submissions in the caller's original probe order.
    std::optional<std::array<unsigned,2>> canary_submitted{};
    bool passed{};
    // Foreground stage maxima over valid scheduled deliveries. The last
    // two stage bounds remove only proven overlap with older tickets.
    std::uint64_t max_submit_ns{}, max_queue_ns{}, max_service_ns{}, max_collect_ns{}, max_consume_ns{};
    std::uint64_t max_dispatch_ns{}, max_unshared_collect_ns{}, reservation_ns{};
    clock::time_point previous_finish_floor{}, previous_consumed{};
    void observe_delivery(clock::time_point offered,clock::time_point published,
                          const DeadlineCompletion&,clock::time_point taken,clock::time_point consumed);
};
bool prefer(const Goal&,const std::array<Window,2>&,const std::array<Window,2>&);
bool drifted(const Saved&,const std::array<Window,2>&) noexcept;
bool matches_reference(std::span<const float>,std::span<const float>) noexcept;
struct Arrivals {
    std::uint64_t horizon{};
    // Immutable offsets are shared by every candidate, repeat and confirmation.
    std::vector<std::uint64_t> foreground, background;
    explicit Arrivals(const Goal&);
};
Window replay_arrivals(Prepared&, const Candidate&, const Goal&, const Arrivals&,
                       std::array<std::span<const float>,2> inputs, std::array<std::span<const float>,2> references,
                       bool alternate,unsigned round);
Window measure(Prepared&, const Candidate&,const Goal&,std::span<const float> input,
               std::span<const float> expected,bool enforce,
               clock::time_point limit=clock::time_point::max());
struct PreparationTimeout : std::runtime_error {
    PreparationTimeout() : std::runtime_error("automatic preparation budget exhausted") {}
};
inline void check_budget(clock::time_point limit) {
    if (limit!=clock::time_point::max() && clock::now()>=limit) throw PreparationTimeout{};
}
struct Decision {
    std::unique_ptr<Prepared> prepared;
    Shape input,output;
    int device{-1};
    unsigned slots{};
    std::uint64_t admission{};
    std::int64_t expires{};
    clock::time_point valid_until{clock::time_point::max()};
    std::string key, selected;
    std::string json; // setup diagnostics object without closing brace
};
struct CudaReferences {
    std::string_view payload;
    std::span<const float> values;
};
Decision plan(const std::filesystem::path&, std::optional<std::span<const float>>, const Goal&,
              std::optional<CudaReferences> external=std::nullopt,
              std::optional<std::span<const float>> canaries=std::nullopt,
              std::string_view refresh_key={});
} // namespace axon::inference::detail
