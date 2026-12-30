#pragma once

#include "../profile_directory.hpp"
#include "inference.hpp"
#include <set>

namespace axon::db {

// Setup only. Reuse measurements made by the same application. No discovery
// SQL, live workload generation, DDL, or unqualified pipeline fallback.
class AutomaticProfiles {
    std::filesystem::path directory_;

    static std::uint64_t now() {
        const auto time = std::chrono::floor<std::chrono::seconds>(
            std::chrono::system_clock::now()).time_since_epoch().count();
        if (time <= 0) throw std::runtime_error("invalid database profile clock");
        return static_cast<std::uint64_t>(time);
    }

public:
    AutomaticProfiles() : directory_(axon::profile_directory()) {}
    explicit AutomaticProfiles(std::filesystem::path directory) : directory_(std::move(directory)) {
        if (directory_.empty()) throw std::invalid_argument("empty database profile directory");
    }

    [[nodiscard]] const std::filesystem::path& directory() const noexcept { return directory_; }

    // Caller retains ownership of transaction boundaries. A cache miss may
    // only select a serial single row when there is no latency requirement.
    [[nodiscard]] BatchPlan configure(PoolOptions& options, const BatchProfileKey& key,
                                      BatchPolicy policy = {}) const {
        if (!key.storage || !key.durability)
            throw std::invalid_argument("missing storage or durability identity");
        const auto samples = load_batch_profile(directory_, key);
        PoolOptions staged{.driver = options.driver, .pipeline_bytes = options.pipeline_bytes,
                           .pipeline_rows = options.pipeline_rows};
        auto plan = configure_batch(staged, key, samples, policy);
        if (!plan.rows) throw std::runtime_error("not_qualified. no admissible database batch");
        options.pipeline_rows = staged.pipeline_rows;
        return plan;
    }

    // Offline only. Use the same application binary, model, inputs and goals
    // as the DB worker. The DB path still needs its own paired validation.
    [[nodiscard]] std::string qualify_session(PipelineSpec& spec, PathKey& key) const {
        auto goal = spec.goal;
        if (goal.profiles.empty()) goal.profiles = directory_;
        if (key.expected_calls && key.expected_calls != goal.expected_calls)
            throw std::invalid_argument("database and inference reuse horizons differ");
        goal.profiling = inference::Profiling::qualify;
        auto session = spec.example.empty() ? inference::Session::prepare(spec.model, goal)
                                            : inference::Session::prepare(spec.model, spec.example, goal);
        goal.require_key = session.profile_key();
        goal.require_route = session.selected_route();
        const auto binding = session_binding(goal.require_key, goal.require_route);
        if (key.model && key.model != binding)
            throw std::invalid_argument("changed database session binding");
        auto report = session.explain();
        goal.profiling = inference::Profiling::automatic;
        key.expected_calls = goal.expected_calls;
        key.model = binding;
        spec.goal = std::move(goal);
        return report;
    }

    // Only inspect application-registered routes. A file cannot introduce a
    // new route, change the policy, or supply executable callbacks.
    [[nodiscard]] PathPlan recommend(const PathKey& key, std::span<const std::uint64_t> ids,
                                     PathPolicy policy = {}) const {
        std::set<std::uint64_t> seen;
        std::vector<PathProfile> profiles;
        for (auto id : ids) {
            if (!id || !seen.insert(id).second)
                throw std::invalid_argument("invalid or duplicate database candidate");
            if (auto entry = load_path_profile(directory_, key, id, policy))
                profiles.push_back(std::move(*entry));
        }
        return db::recommend(key, profiles, now(), policy);
    }

    // One offline publisher per key and route. Save evidence, not a decision.
    // A newer failed replay must also supersede a previously passing one.
    [[nodiscard]] PathPlan publish(const PathKey& key, const PathProfile& evidence,
                                   PathPolicy policy = {}) const {
        auto plan = db::recommend(key, {&evidence, 1}, now(), policy);
        if (plan.status == PathStatus::unsupported || plan.status == PathStatus::stale)
            throw std::invalid_argument(plan.explain());
        if (auto old = load_path_profile(directory_, key, evidence.candidate_id, policy);
            old && old->measured_at >= evidence.measured_at)
            throw std::invalid_argument("database evidence must be newer than the previous replay");
        if (!save_path_profile(directory_, key, evidence, policy))
            throw std::runtime_error("could not persist database evidence");
        return plan;
    }

    // Offline only. The application owns data, isolation and the absolute
    // arrival trace. Each call must return a new, independently verified run.
    // Alternate order across pairs without dropping slow or rejected offers.
    enum class Route { baseline, candidate };
    template<class Replay>
    [[nodiscard]] PathPlan qualify_path(const PathKey& key, std::uint64_t candidate_id,
                                        std::uint64_t tuning_run, Replay&& replay,
                                        PathPolicy policy = {}, unsigned pairs = 6) const {
        if (!candidate_id || !tuning_run || pairs < 6 || pairs > 64 || pairs % 2 ||
            db::recommend(key, {}, now(), policy).status == PathStatus::unsupported)
            throw std::invalid_argument("invalid offline replay identity, policy or pair count");
        PathProfile profile{path_profile_id(key, policy), candidate_id, tuning_run, 0, {}};
        profile.validation.reserve(pairs);
        for (unsigned i=0; i<pairs; ++i) {
            PathPair pair;
            pair.candidate_first = i % 2 != 0;
            auto measure = [&](Route route) {
                auto& run = route == Route::baseline ? pair.baseline : pair.candidate;
                run = std::invoke(replay, i, route);
            };
            measure(pair.candidate_first ? Route::candidate : Route::baseline);
            measure(pair.candidate_first ? Route::baseline : Route::candidate);
            profile.validation.push_back(pair);
        }
        profile.measured_at = now();
        return publish(key, profile, policy);
    }

    // Only the winner's factory runs. It must return the corresponding
    // candidate_id and offline Session require_key/require_route unchanged.
    template<class Factory>
    [[nodiscard]] InferencePipeline prepare(const PathKey& key, std::span<const std::uint64_t> ids,
                                           Factory&& make_spec, PathPolicy policy = {}) const {
        const auto plan = recommend(key, ids, policy);
        if (plan.status != PathStatus::qualified) throw std::runtime_error(plan.explain());
        const auto id = plan.require_qualified(key, now(), policy);
        PipelineSpec spec = std::invoke(std::forward<Factory>(make_spec), id);
        spec.goal.profiling = inference::Profiling::automatic;
        if (spec.goal.profiles.empty()) spec.goal.profiles = directory_;
        auto pipeline = InferencePipeline::prepare(std::move(spec), plan, key, policy);
        // The factory and Session setup may take time. Never admit work if
        // the DB evidence was replaced or invalidated during preparation.
        const auto latest = recommend(key, {&id, 1}, policy);
        if (latest.status != PathStatus::qualified || latest.measured_at() != plan.measured_at())
            throw std::runtime_error("database evidence changed during preparation");
        return pipeline;
    }

    [[nodiscard]] InferencePipeline prepare(PipelineSpec spec, const PathKey& key,
                                           PathPolicy policy = {}) const {
        const auto id = spec.candidate_id;
        return prepare(key, {&id, 1}, [&](std::uint64_t) { return std::move(spec); }, policy);
    }
};

} // namespace axon::db
