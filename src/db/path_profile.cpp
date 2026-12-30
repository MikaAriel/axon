#include <axon/db/path_profile.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <locale>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace axon::db {
namespace {
using U64 = std::uint64_t;
constexpr std::size_t max_pairs = 64;
constexpr std::size_t max_bytes = 32 * 1024;
constexpr std::string_view version = "axon.db.path.v1";

// The application supplies non-secret workload identities. This checksum
// detects accidental changes, not forged records from another trust domain.
U64 checksum(std::string_view text) {
    U64 value = 14695981039346656037ULL;
    for (unsigned char c : text) value = (value ^ c) * 1099511628211ULL;
    return value;
}

bool valid(const PathKey& k, const PathPolicy& p) {
    const auto& b = k.batch;
    return (b.driver == Driver::sqlite || b.driver == Driver::postgresql) &&
           b.client_version && b.server_version && b.storage && b.durability && b.row_bytes && b.clients &&
           (!b.pipeline || (b.driver == Driver::postgresql && b.pipeline_bytes)) &&
           k.query && k.schema && k.security && k.topology && k.workload && k.model && k.limits &&
           k.period_ns && k.period_ns <= INT64_MAX && k.deadline_ns && k.deadline_ns <= INT64_MAX &&
           k.expected_calls && k.concurrency && k.burst &&
           (p.objective == Profile::latency || p.objective == Profile::throughput) &&
           p.min_arrivals && p.max_age_seconds;
}

bool fresh(U64 measured_at, U64 now, const PathPolicy& policy) {
    return measured_at && measured_at <= now && now - measured_at < policy.max_age_seconds;
}

struct Ratio {
    U64 numerator, denominator;
    // Compare ratios exactly on 32- and 64-bit targets without overflowing
    // cross-products. Taking reciprocals reverses each strict comparison.
    bool operator<(Ratio other) const {
        auto [a, b] = *this;
        auto [c, d] = other;
        for (;;) {
            if (a / b != c / d) return a / b < c / d;
            if (!(a % b) || !(c % d)) return a % b < c % d;
            const U64 left = a % b, right = c % d;
            a = d;
            c = b;
            b = right;
            d = left;
        }
    }
    long double value() const { return static_cast<long double>(numerator) / denominator; }
};

bool complete(const PathRun& r, const PathPolicy& p) {
    return r.verified && r.run_id && r.trace_id && r.offered >= p.min_arrivals &&
           r.offered <= UINT64_MAX / 11 && r.consumed && r.consumed <= r.offered &&
           r.p99_ns && r.p99_ns <= r.max_ns && r.max_ns <= UINT64_MAX / 11 &&
           r.interval_ns && r.background_consumed <= r.background_offered;
}

std::string assess(const PathProfile& profile, const PathKey& key, const PathPolicy& policy,
                   long double& score) {
    const auto size = profile.validation.size();
    if (!profile.candidate_id || !profile.tuned_run_id) return "missing path or tuning identity";
    if (size < 6 || size > max_pairs || size % 2) return "need 6 to 64 balanced validation pairs";

    std::set<U64> seen{profile.tuned_run_id};
    std::size_t first{};
    std::vector<Ratio> ratios;
    const bool latency = policy.objective == Profile::latency;
    for (const auto& pair : profile.validation) {
        const auto& b = pair.baseline;
        const auto& c = pair.candidate;
        for (const auto* run : {&b, &c}) {
            if (!complete(*run, policy)) return "incomplete or unverified replay";
            const auto periods = 1 + (run->offered - 1) / key.burst;
            if (periods > UINT64_MAX / key.period_ns || run->interval_ns != periods * key.period_ns)
                return "offered schedule contradicts period or burst";
            if (!seen.insert(run->run_id).second) return "reused tuning or validation run";
            if (Ratio{run->background_consumed, run->interval_ns} <
                Ratio{policy.min_background_per_second, 1'000'000'000})
                return "background delivery below floor";
        }
        if (b.trace_id != c.trace_id || b.interval_ns != c.interval_ns ||
            b.offered != c.offered || b.background_offered != c.background_offered)
            return "different offered trace or window";
        if (c.consumed != c.offered || c.max_ns >= key.deadline_ns)
            return "missed arrival or deadline";
        if (b.consumed == b.offered && b.max_ns >= key.deadline_ns)
            return "baseline deadline contradicts on-time count";
        if (latency && c.p99_ns > b.p99_ns) return "p99 regression";
        first += pair.candidate_first;
        ratios.push_back(latency ? Ratio{c.p99_ns, b.p99_ns} : Ratio{c.consumed, b.consumed});
    }
    if (first * 2 != size) return "unbalanced execution order";
    std::sort(ratios.begin(), ratios.end());
    const auto lo = ratios[size / 2 - 1], hi = ratios[size / 2];
    // 5 * (lo + hi) is ten times the median. complete() bounds operands.
    if (latency) {
        if (Ratio{9 * hi.denominator - 5 * hi.numerator, hi.denominator} <
            Ratio{5 * lo.numerator, lo.denominator})
            return "median p99 ratio above 0.90";
    } else if (5 * hi.numerator < 11 * hi.denominator &&
               Ratio{5 * lo.numerator, lo.denominator} <
               Ratio{11 * hi.denominator - 5 * hi.numerator, hi.denominator}) {
        return "median delivery ratio below 1.10";
    }
    score = (lo.value() + hi.value()) / 2;
    return {};
}
} // namespace

std::string path_profile_id(const PathKey& k, PathPolicy p) {
    if (!valid(k, p)) throw std::invalid_argument("incomplete database path contract");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << version << ' ' << batch_profile_id(k.batch) << ' ' << k.query << ' ' << k.schema
        << ' ' << k.security << ' ' << k.topology << ' ' << k.workload << ' ' << k.model
        << ' ' << k.limits << ' ' << k.period_ns << ' ' << k.deadline_ns << ' ' << k.expected_calls
        << ' ' << k.concurrency << ' ' << k.burst << ' ' << int(p.objective) << ' ' << p.min_arrivals
        << ' ' << p.min_background_per_second << ' ' << p.max_age_seconds;
    return std::to_string(checksum(out.view()));
}

PathPlan recommend(const PathKey& key, std::span<const PathProfile> profiles, U64 now, PathPolicy policy) {
    PathPlan result;
    if (!valid(key, policy) || !now) {
        result.status = PathStatus::unsupported;
        result.reason_ = "incomplete identity, clock or policy";
        return result;
    }
    result.key_ = path_profile_id(key, policy);
    std::ostringstream log;
    log.imbue(std::locale::classic());
    if (profiles.empty()) log << "no independent replay evidence";
    std::set<U64> paths;
    long double best{};
    bool current = false;
    for (const auto& profile : profiles) {
        const auto id = profile.candidate_id;
        log << "path " << id << ' ';
        if (profile.key != result.key_ || !fresh(profile.measured_at, now, policy)) {
            log << "stale key or timestamp. ";
            continue;
        }
        current = true;
        // Do not choose the more favorable of two receipts for one path.
        if (!paths.insert(id).second) {
            result.candidate_id = result.selected_ = 0;
            result.reason_ = "duplicate path evidence";
            return result;
        }
        long double score{};
        if (auto reason = assess(profile, key, policy, score); !reason.empty()) {
            log << reason << ". ";
            continue;
        }
        const bool latency = policy.objective == Profile::latency;
        log << profile.validation.size() << " pairs, measured " << profile.measured_at
            << (latency ? ", median p99 ratio " : ", median delivery ratio ") << score << ". ";
        if (!result.selected_ || (latency ? score < best : score > best) ||
            (score == best && id < result.selected_)) {
            result.candidate_id = result.selected_ = id;
            result.measured_at_ = profile.measured_at;
            best = score;
        }
    }
    if (result.selected_) result.status = PathStatus::qualified;
    else if (!profiles.empty() && !current) result.status = PathStatus::stale;
    result.reason_ = log.str();
    return result;
}

std::string PathPlan::explain() const {
    switch (status) {
    case PathStatus::qualified: return "qualified path " + std::to_string(candidate_id) + ". " + reason_;
    case PathStatus::stale: return "stale. " + reason_;
    case PathStatus::unsupported: return "unsupported. " + reason_;
    default: return "not_qualified. " + reason_;
    }
}

U64 PathPlan::require_qualified() const {
    if (status != PathStatus::qualified || !selected_ || candidate_id != selected_)
        throw std::runtime_error("database path not qualified");
    return selected_;
}

U64 PathPlan::require_qualified(const PathKey& k, U64 now, PathPolicy p) const {
    if (!fresh(measured_at_, now, p) || key_ != path_profile_id(k, p))
        throw std::runtime_error("stale database path");
    return require_qualified();
}

namespace {
void write_run(std::ostream& out, const PathRun& r) {
    out << r.run_id << ' ' << r.trace_id << ' ' << r.offered << ' ' << r.consumed << ' '
        << r.p99_ns << ' ' << r.max_ns << ' ' << r.background_offered << ' '
        << r.background_consumed << ' ' << r.interval_ns << ' ' << r.verified << '\n';
}

std::istream& read_run(std::istream& in, PathRun& r) {
    return in >> r.run_id >> r.trace_id >> r.offered >> r.consumed >> r.p99_ns >> r.max_ns >>
           r.background_offered >> r.background_consumed >> r.interval_ns >> r.verified;
}

std::string encode(const PathProfile& profile) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << version << ' ' << profile.key << ' ' << profile.candidate_id << ' '
        << profile.tuned_run_id << ' ' << profile.measured_at << ' ' << profile.validation.size() << '\n';
    for (const auto& pair : profile.validation) {
        out << pair.candidate_first << '\n';
        write_run(out, pair.baseline);
        write_run(out, pair.candidate);
    }
    auto hash = checksum(out.view());
    out << hash << '\n';
    return out.str();
}

struct File {
    int fd;
    explicit File(int n = -1) : fd(n) {}
    File(const File&) = delete;
    File(File&& other) noexcept : fd(std::exchange(other.fd, -1)) {}
    bool close() noexcept { return fd < 0 || ::close(std::exchange(fd, -1)) == 0; }
    ~File() { close(); }
};

File private_directory(const std::filesystem::path& root) {
    if (root.empty() || root.native().find('\0') != std::string::npos) return File{};
    constexpr int flags = O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW;
    File directory(open(root.is_absolute() ? "/" : ".", flags));
    for (const auto& name : root.relative_path()) {
        if (name.empty() || name == ".") continue;
        if (name == ".." || directory.fd < 0) return File{};
        File child(openat(directory.fd, name.c_str(), flags));
        std::swap(child.fd, directory.fd);
    }
    struct stat st{};
    if (directory.fd < 0 || fstat(directory.fd, &st) || st.st_uid != geteuid() ||
        (st.st_mode & 07777) != 0700)
        return File{};
    return directory;
}

bool trusted(const struct stat& st) {
    return S_ISREG(st.st_mode) && st.st_uid == geteuid() && st.st_nlink == 1 && !(st.st_mode & 0077);
}

std::string filename(const std::string& key, U64 id) {
    return "axon-db-path-" + key + "-" + std::to_string(id) + ".profile";
}
} // namespace

bool save_path_profile(const std::filesystem::path& root, const PathKey& key, const PathProfile& profile,
                       PathPolicy policy) {
    if (!valid(key, policy) || profile.key != path_profile_id(key, policy) || !profile.candidate_id ||
        !profile.measured_at || !profile.tuned_run_id || profile.validation.empty() ||
        profile.validation.size() > max_pairs)
        return false;
    auto dir = private_directory(root);
    if (dir.fd < 0) return false;
    const auto target = filename(profile.key, profile.candidate_id);
    struct stat st{};
    const bool exists = fstatat(dir.fd, target.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0;
    if (exists ? !trusted(st) : errno != ENOENT) return false;
    static std::atomic<unsigned> sequence{};
    const auto tmp = target + "." + std::to_string(getpid()) + "." + std::to_string(++sequence);
    const auto bytes = encode(profile);
    File file(openat(dir.fd, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
    if (file.fd < 0) return false;
    if (fchmod(file.fd, 0600) || write(file.fd, bytes.data(), bytes.size()) != ssize_t(bytes.size()) ||
        fsync(file.fd) || !file.close() || renameat(dir.fd, tmp.c_str(), dir.fd, target.c_str())) {
        unlinkat(dir.fd, tmp.c_str(), 0);
        return false;
    }
    return fsync(dir.fd) == 0;
}

std::optional<PathProfile> load_path_profile(const std::filesystem::path& root, const PathKey& key,
                                             U64 candidate_id, PathPolicy policy) {
    if (!valid(key, policy) || !candidate_id) return {};
    auto dir = private_directory(root);
    if (dir.fd < 0) return {};
    const auto id = path_profile_id(key, policy);
    const auto name = filename(id, candidate_id);
    File file(openat(dir.fd, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    struct stat st{};
    if (file.fd < 0 || fstat(file.fd, &st) || !trusted(st) || st.st_size <= 0 ||
        U64(st.st_size) > max_bytes)
        return {};
    std::string bytes(max_bytes + 1, '\0');
    if (read(file.fd, bytes.data(), bytes.size()) != st.st_size) return {};
    bytes.resize(st.st_size);
    std::istringstream in(bytes);
    in.imbue(std::locale::classic());
    std::string schema;
    PathProfile profile;
    std::size_t size{};
    if (!(in >> schema >> profile.key >> profile.candidate_id >> profile.tuned_run_id >>
          profile.measured_at >> size) || schema != version || profile.key != id ||
        profile.candidate_id != candidate_id || !profile.tuned_run_id || !profile.measured_at ||
        !size || size > max_pairs)
        return {};
    profile.validation.resize(size);
    for (auto& pair : profile.validation) {
        if (!(in >> pair.candidate_first) || !read_run(in, pair.baseline) || !read_run(in, pair.candidate))
            return {};
    }
    if (encode(profile) != bytes) return {};
    return profile;
}
} // namespace axon::db
