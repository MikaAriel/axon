#include <axon/fabric_planner.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace axon::fabric {
namespace {
constexpr auto limit = std::numeric_limits<Count>::max();
using Indices = std::array<std::size_t, max_workers>;
using Sizes = std::array<Count, max_workers>;

bool valid(Time t) {
    return t.p50_ns >= 0 && t.p99_ns >= t.p50_ns && std::isfinite(t.p99_ns);
}
bool remote(Device d) { return d == Device::remote_cpu || d == Device::remote_gpu; }
bool valid(const Request& job, std::span<const Profile> profiles) {
    return job.data.dataset && job.data.version && job.data.rows &&
           job.data.first_row <= limit - job.data.rows && job.repeats && job.now_ns &&
           (job.worker_limit == 1 || job.worker_limit == 2 || job.worker_limit == 4) &&
           profiles.size() <= max_profiles && valid(job.merge);
}
Time operator+(Time a, Time b) { return {a.p50_ns + b.p50_ns, a.p99_ns + b.p99_ns}; }
Time operator/(Time t, double n) { return {t.p50_ns / n, t.p99_ns / n}; }
Time transfer(const Profile& p, Count bytes) {
    if (!bytes) return {};
    return {bytes * 1e9 / p.bytes_per_second, bytes * 1e9 / p.tail_bytes_per_second};
}
double blend(Time t, double tail) { return (1 - tail) * t.p50_ns + tail * t.p99_ns; }

bool better(const Plan& p, const Plan& best) {
    if (!best.count) return true;
    const double a = blend(p.amortized, .2), b = blend(best.amortized, .2);
    if (a != b) return a < b;
    if (p.amortized.p99_ns != best.amortized.p99_ns)
        return p.amortized.p99_ns < best.amortized.p99_ns;
    return p.count < best.count;
}

Time setup(const Profile& p, Count bytes) {
    return p.setup + transfer(p, bytes) + (bytes && remote(p.kind) ? p.rtt : Time{});
}

// Balance an affine cost per worker. Solve sum(max(1,(finish-offset)/slope))
// = rows, then assign the few residual rows to the earliest next finish.
Sizes split(const Request& job, std::span<const Profile> profiles, std::span<const std::size_t> ids,
            double tail) {
    Sizes sizes{};
    std::array<long double, max_workers> offset{}, slope{};
    const std::size_t n = ids.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& p = profiles[ids[i]];
        const auto once = p.setup + (remote(p.kind) && p.stage_bytes_per_row ? p.rtt : Time{});
        offset[i] = blend(p.queue + p.rtt + transfer(p, p.fixed_bytes_per_call) + once / job.repeats, tail);
        slope[i] = blend(p.compute_per_row + transfer(p, p.call_bytes_per_row) +
                         transfer(p, p.stage_bytes_per_row) / job.repeats, tail);
        if (!std::isfinite(offset[i]) || !std::isfinite(slope[i]) || slope[i] <= 0) return {};
    }
    Count remaining = job.data.rows;
    for (std::size_t pass = 0; pass < n; ++pass) {
        long double numerator = remaining, denominator = 0;
        for (std::size_t i = 0; i < n; ++i) if (!sizes[i]) {
            numerator += offset[i] / slope[i];
            denominator += 1 / slope[i];
        }
        const auto finish = numerator / denominator;
        if (!std::isfinite(finish)) return {};
        bool fixed = false;
        for (std::size_t i = 0; i < n; ++i) if (!sizes[i] && finish < offset[i] + slope[i]) {
            sizes[i] = 1;
            --remaining;
            fixed = true;
        }
        if (fixed) continue;
        for (std::size_t i = 0; i < n; ++i) if (!sizes[i]) {
            const auto rows = std::max(1.L, std::floor((finish - offset[i]) / slope[i]));
            if (rows >= std::ldexp(1.L, 64) || static_cast<Count>(rows) > remaining) return {};
            sizes[i] = static_cast<Count>(rows);
            remaining -= sizes[i];
        }
        break;
    }
    if (remaining > n) return {};
    while (remaining) {
        std::size_t first = 0;
        auto next = [&](std::size_t i) { return offset[i] + (sizes[i] + 1) * slope[i]; };
        for (std::size_t i = 1; i < n; ++i) if (next(i) < next(first)) first = i;
        ++sizes[first];
        --remaining;
    }
    return sizes;
}

void consider(const Request& job, std::span<const Profile> profiles,
              std::span<const std::size_t> ids, const Sizes& sizes, Plan& best) {
    Plan plan{job.data, job.repeats};
    Count first = job.data.first_row;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto& p = profiles[ids[i]];
        const auto rows = sizes[i];
        if (!rows || p.stage_bytes_per_row > (limit - plan.stage_bytes) / rows ||
            p.fixed_bytes_per_call > limit - plan.call_bytes ||
            p.call_bytes_per_row > (limit - plan.call_bytes - p.fixed_bytes_per_call) / rows) return;
        const Count stage = rows * p.stage_bytes_per_row;
        const Count call = rows * p.call_bytes_per_row + p.fixed_bytes_per_call;
        const auto once = setup(p, stage);
        const Time compute{rows * p.compute_per_row.p50_ns, rows * p.compute_per_row.p99_ns};
        const auto latency = compute + p.queue + p.rtt + transfer(p, call);
        if (!valid(once) || !valid(latency)) return;
        plan.parts[plan.count++] = {ids[i], p, first, rows, stage, call, once, latency};
        first += rows;
        plan.stage_bytes += stage;
        plan.call_bytes += call;
        // Conservative serial preparation. Calls execute concurrently.
        plan.setup = plan.setup + once;
        plan.call.p50_ns = std::max(plan.call.p50_ns, latency.p50_ns);
        plan.call.p99_ns = std::max(plan.call.p99_ns, latency.p99_ns);
    }
    if (first != job.data.first_row + job.data.rows) return;
    if (plan.count > 1) plan.call = plan.call + job.merge;
    plan.amortized = plan.call + plan.setup / job.repeats;
    if (valid(plan.amortized) && better(plan, best)) best = plan;
}

std::optional<Count> crossover(const Plan& local, const Plan& candidate) {
    const double saved = local.call.p50_ns - candidate.call.p50_ns;
    if (saved <= 0) return {};
    const auto calls = std::ceil((candidate.setup.p50_ns - local.setup.p50_ns) / saved);
    if (calls >= std::ldexp(1., 64)) return {};
    return static_cast<Count>(std::max(1., calls));
}

Reason qualify(const Decision& d, const Holdout* h) {
    if (!h) return Reason::missing_holdout;
    const auto valid_metrics = [](const Metrics& m) {
        return m.throughput > 0 && std::isfinite(m.throughput) &&
               valid(m.latency) && m.latency.p50_ns > 0;
    };
    if (!h->matched_and_correct || h->baseline != d.baseline || h->candidate != *d.candidate ||
        !valid_metrics(h->local) || !valid_metrics(h->fabric)) return Reason::unmatched_holdout;
    if (h->fabric.latency.p99_ns > h->local.latency.p99_ns) return Reason::worse_tail;
    if (h->fabric.throughput / h->local.throughput >= 1.6 ||
        h->fabric.latency.p50_ns / h->local.latency.p50_ns <= .8) return Reason::accepted;
    return Reason::missed_goal;
}
}  // namespace

Exclusion FabricPlanner::exclude(const Profile& p, Count now) noexcept {
    if (!p.trusted) return Exclusion::untrusted;
    if (!p.ready) return Exclusion::unavailable;
    if (now < p.measured_at_ns || now - p.measured_at_ns >= p.ttl_ns) return Exclusion::expired;
    if (p.measured.worker != p.current.worker || p.measured.device != p.current.device)
        return Exclusion::changed_device;
    if (p.measured.version != p.current.version) return Exclusion::changed_version;
    if (p.measured.link != p.current.link) return Exclusion::changed_link;
    const auto bw = p.bytes_per_second, tail = p.tail_bytes_per_second;
    if (!p.measured.worker || !p.measured.device || !p.measured.version || !p.measured.link ||
        p.kind > Device::remote_gpu || p.kind < Device::local_cpu ||
        ((p.kind == Device::local_cpu || p.kind == Device::remote_cpu) && !p.threads) ||
        !valid(p.setup) || !valid(p.compute_per_row) || p.compute_per_row.p50_ns <= 0 ||
        !valid(p.queue) || !valid(p.rtt) || (remote(p.kind) && !p.rtt.p50_ns) ||
        !std::isfinite(bw) || !std::isfinite(tail) || tail < 0 || bw < tail ||
        ((p.stage_bytes_per_row || p.call_bytes_per_row || p.fixed_bytes_per_call) && tail <= 0))
        return Exclusion::invalid;
    return Exclusion::none;
}

result<Decision> FabricPlanner::choose(const Request& job, std::span<const Profile> profiles,
                                       const Holdout* h) noexcept {
    if (!valid(job, profiles)) return std::unexpected(failure{status::invalid, delivery::not_sent});
    Decision d;
    Plan best;
    unsigned eligible{};
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        d.exclusions[i] = exclude(profiles[i], job.now_ns);
        if (d.exclusions[i] == Exclusion::none) eligible |= 1U << i;
    }
    for (unsigned mask = eligible; mask; mask = (mask - 1) & eligible) {
        const auto count = static_cast<std::size_t>(std::popcount(mask));
        if (count == 3 || count > job.worker_limit || count > job.data.rows) continue;
        Indices indices{};
        bool has_remote = false, duplicate = false;
        std::size_t n = 0;
        for (unsigned bits = mask; bits; bits &= bits - 1) {
            const auto i = std::countr_zero(bits);
            for (std::size_t j = 0; j < n; ++j)
                duplicate |= profiles[indices[j]].current.worker == profiles[i].current.worker;
            has_remote |= remote(profiles[i].kind);
            indices[n++] = i;
        }
        if (duplicate || (!has_remote && count > 1)) continue;
        const std::span ids{indices.data(), n};
        if (n == 1) {
            consider(job, profiles, ids, Sizes{job.data.rows}, has_remote ? best : d.baseline);
        } else {
            for (double tail : {0., .2, 1.}) consider(job, profiles, ids, split(job, profiles, ids, tail), best);
        }
    }
    if (!d.baseline.count) return std::unexpected(failure{status::unavailable, delivery::not_sent});
    d.selected = d.baseline;
    if (best.count) {
        d.candidate = best;
        d.break_even_calls = crossover(d.baseline, best);
        d.reason = qualify(d, h);
        if (d.reason == Reason::accepted) d.selected = best;
    }
    return d;
}

result<Plan> FabricPlanner::fallback(const Request& job, std::span<const Profile> profiles,
                                    std::size_t failed, std::size_t started, failure error) noexcept {
    if (started || failed >= profiles.size() || error.sent != delivery::not_sent ||
        (error.reason != status::unavailable && error.reason != status::busy && error.reason != status::closed))
        return std::unexpected(started ? failure{error.reason, delivery::uncertain} : error);
    if (!valid(job, profiles)) return std::unexpected(failure{status::invalid, delivery::not_sent});
    Plan best;
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        const auto& p = profiles[i];
        if (remote(p.kind) || p.current.worker == profiles[failed].current.worker ||
            exclude(p, job.now_ns) != Exclusion::none) continue;
        consider(job, profiles, {&i, 1}, Sizes{job.data.rows}, best);
    }
    if (!best.count) return std::unexpected(error);
    return best;
}

LanguageWork classify(const Profile& p, Count now, Link link, Count bytes, double saved) noexcept {
    if (!remote(p.kind) || FabricPlanner::exclude(p, now) != Exclusion::none ||
        !bytes || !p.tail_bytes_per_second || !std::isfinite(saved) || saved <= 0)
        return LanguageWork::unavailable;
    return link == Link::lan && (p.rtt + p.queue + transfer(p, bytes)).p99_ns < saved
        ? LanguageWork::pipeline_candidate : LanguageWork::independent_only;
}
}  // namespace axon::fabric
