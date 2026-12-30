#include <axon/db/path_profile.hpp>

#include <fstream>
#include <source_location>
#include <sys/stat.h>

namespace {
using namespace axon::db;
namespace fs = std::filesystem;

void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) throw std::runtime_error("path profile failure at line " + std::to_string(where.line()));
}

void rejected(auto&& fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return;
    }
    check(false);
}

struct Scratch {
    fs::path dir;
    Scratch() {
        char path[] = "/tmp/axon-db-path.XXXXXXXX";
        if (!mkdtemp(path)) throw std::runtime_error("cannot create private directory");
        dir = path;
    }
    ~Scratch() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }
};

const PathKey key{
    .batch = {.driver = Driver::sqlite, .client_version = 1, .server_version = 2,
              .storage = 3, .durability = 4, .row_bytes = 32},
    .query = 5, .schema = 6, .security = 7, .topology = 8, .workload = 9, .model = 10, .limits = 11,
    .period_ns = 1'000'000, .deadline_ns = 1'000, .expected_calls = 10'000
};
const PathPolicy policy{.min_background_per_second = 900, .max_age_seconds = 100};

PathProfile evidence(PathPolicy p = policy) {
    PathProfile profile{path_profile_id(key, p), 2, 3, 100, {}};
    for (std::uint64_t i = 0; i < 6; ++i) {
        PathRun baseline{10 + i, 8, 10'000, 10'000, 900, 950, 10'000, 9'000, 10'000'000'000ULL, true};
        auto candidate = baseline;
        candidate.run_id += 10;
        candidate.p99_ns = i < 3 ? 800 : 820;
        profile.validation.push_back({baseline, candidate, i < 3});
    }
    return profile;
}

PathPlan decide(const PathProfile& p, PathPolicy limits = policy) {
    return recommend(key, {&p, 1}, 150, limits);
}

void rejects_change(auto&& edit) {
    auto p = evidence();
    edit(p.validation.front());
    auto plan = decide(p);
    check(plan.status == PathStatus::not_qualified && plan.candidate_id == 0);
    check(plan.explain().starts_with("not_qualified"));
    rejected([&] { (void)plan.require_qualified(); });
}
} // namespace

int main() {
    auto valid = evidence();
    auto plan = decide(valid);
    check(plan.status == PathStatus::qualified && plan.require_qualified() == 2);
    check(plan.explain().find("6 pairs") != std::string::npos);
    check(plan.require_qualified(key, 199, policy) == 2);
    rejected([&] { (void)plan.require_qualified(key, 200, policy); });
    rejected([&] { (void)plan.require_qualified(key, 99, policy); });
    rejected([&] { (void)plan.require_qualified(key, 100, {}); });
    plan.candidate_id = 1;
    rejected([&] { (void)plan.require_qualified(); });

    std::vector<PathProfile> profiles{valid, valid};
    check(recommend(key, profiles, 150, policy).status == PathStatus::not_qualified);
    profiles.back().candidate_id = 3;
    profiles.back().validation.front().candidate.p99_ns = 790;
    check(recommend(key, profiles, 150, policy).require_qualified() == 2); // unchanged median, lower ID
    for (auto& pair : profiles.back().validation) pair.candidate.p99_ns = 790;
    check(recommend(key, profiles, 150, policy).require_qualified() == 3);
    check(recommend(key, {}, 150, policy).status == PathStatus::not_qualified);
    check(recommend(key, profiles, 200, policy).status == PathStatus::stale);
    check(recommend(key, profiles, 99, policy).status == PathStatus::stale);
    check(recommend(key, profiles, 150).status == PathStatus::stale);
    check(recommend(key, profiles, 0, policy).status == PathStatus::unsupported);
    check(recommend({}, profiles, 150, policy).status == PathStatus::unsupported);
    check(recommend(key, profiles, 150, {.objective = axon::Profile::balanced}).status ==
          PathStatus::unsupported);
    for (auto member : {&PathKey::query, &PathKey::schema, &PathKey::security, &PathKey::topology,
                        &PathKey::workload, &PathKey::model, &PathKey::limits, &PathKey::period_ns,
                        &PathKey::deadline_ns, &PathKey::expected_calls}) {
        auto changed = key;
        ++(changed.*member);
        check(recommend(changed, profiles, 150, policy).status == PathStatus::stale);
    }
    auto changed = key;
    ++changed.batch.server_version;
    check(recommend(changed, profiles, 150, policy).status == PathStatus::stale);
    auto other_burst = key;
    ++other_burst.burst;
    check(recommend(other_burst, profiles, 150, policy).status == PathStatus::stale);
    auto short_run = valid;
    short_run.validation.resize(4);
    check(decide(short_run).status == PathStatus::not_qualified);
    rejects_change([](auto& p) { p.candidate_first = false; });
    rejects_change([](auto& p) { p.candidate.verified = false; });
    rejects_change([](auto& p) { p.baseline.verified = false; });
    rejects_change([](auto& p) { p.candidate.run_id = 3; });
    rejects_change([](auto& p) { p.candidate.run_id = 15; });
    rejects_change([](auto& p) { ++p.candidate.trace_id; });
    rejects_change([](auto& p) { --p.candidate.consumed; });
    rejects_change([](auto& p) { ++p.candidate.offered; });
    rejects_change([](auto& p) { p.candidate.p99_ns = 901; });
    rejects_change([](auto& p) { p.candidate.p99_ns = 801; }); // just above 0.90 median
    rejects_change([](auto& p) { p.candidate.max_ns = 1000; });
    rejects_change([](auto& p) { p.baseline.max_ns = 1000; });
    rejects_change([](auto& p) { p.candidate.max_ns = UINT64_MAX; });
    rejects_change([](auto& p) { p.candidate.p99_ns = 0; });
    rejects_change([](auto& p) { ++p.candidate.background_offered; });
    rejects_change([](auto& p) { --p.candidate.background_consumed; });
    rejects_change([](auto& p) { ++p.candidate.interval_ns; });
    rejects_change([](auto& p) { ++p.candidate.interval_ns; ++p.baseline.interval_ns; });
    rejects_change([](auto& p) { p.candidate.interval_ns = p.baseline.interval_ns = UINT64_MAX; });

    auto throughput = policy;
    throughput.objective = axon::Profile::throughput;
    auto rate = evidence(throughput);
    check(decide(rate, throughput).status == PathStatus::not_qualified);
    for (auto& pair : rate.validation) {
        pair.baseline.consumed = 9'090;
    }
    check(decide(rate, throughput).require_qualified() == 2);
    for (auto& pair : rate.validation) ++pair.baseline.consumed;
    check(decide(rate, throughput).status == PathStatus::not_qualified);

    Scratch tmp;
    check(save_path_profile(tmp.dir, key, valid, policy));
    auto loaded = load_path_profile(tmp.dir, key, 2, policy);
    check(loaded && decide(*loaded).require_qualified() == 2);
    check(!load_path_profile(tmp.dir, key, 1, policy));
    check(!load_path_profile(tmp.dir, changed, 2, policy));
    check(!load_path_profile(tmp.dir, key, 2));
    check(!save_path_profile(tmp.dir, changed, valid, policy));
    check(save_path_profile(tmp.dir, key, short_run, policy));
    loaded = load_path_profile(tmp.dir, key, 2, policy);
    check(loaded && decide(*loaded).status == PathStatus::not_qualified);
    const fs::path path = fs::directory_iterator(tmp.dir)->path();
    std::ofstream(path, std::ios::app) << "trailing bytes";
    check(!load_path_profile(tmp.dir, key, 2, policy));
    check(save_path_profile(tmp.dir, key, valid, policy));
    check(!chmod(path.c_str(), 0644) && !load_path_profile(tmp.dir, key, 2, policy));
    check(!chmod(path.c_str(), 0600));
    fs::rename(path, tmp.dir / "other");
    fs::create_symlink("other", path);
    check(!load_path_profile(tmp.dir, key, 2, policy));
    check(!save_path_profile(tmp.dir, key, valid, policy));
    fs::remove(path);
    check(save_path_profile(tmp.dir, key, valid, policy));
    fs::create_directory_symlink(tmp.dir, tmp.dir / "link");
    check(!load_path_profile(tmp.dir / "link", key, 2, policy));
    check(!chmod(tmp.dir.c_str(), 0755) && !save_path_profile(tmp.dir, key, valid, policy));
    check(!load_path_profile(tmp.dir, key, 2, policy));
}
