#include <axon/db/profile.hpp>

#include <algorithm>
#include <fcntl.h>
#include <fstream>
#include <locale>
#include <numeric>
#include <sstream>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

#ifndef AXON_DB_BUILD_ID
#define AXON_DB_BUILD_ID "manual"
#endif

namespace axon::db {
namespace {
constexpr std::size_t limit = 128 * 1024;
constexpr std::uint64_t hour_ns = 3'600'000'000'000ULL;

bool valid_key(const BatchProfileKey& k) {
    return (k.driver == Driver::sqlite || k.driver == Driver::postgresql) && k.client_version &&
           k.server_version && k.row_bytes && k.clients &&
           (!k.pipeline || (k.driver == Driver::postgresql && k.pipeline_bytes));
}

bool valid(const BatchProfileKey& k, std::span<const BatchSample> samples) {
    if (!valid_key(k) || samples.empty() || samples.size() > 16) return false;
    bool baseline = false;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto& s = samples[i];
        if (!s.rows || s.rows > 256 || (s.pipeline && (!k.pipeline || s.rows == 1)) ||
            s.elapsed_ns.size() < 20 || s.elapsed_ns.size() > 256 ||
            std::ranges::any_of(s.elapsed_ns, [](auto ns) { return !ns || ns > hour_ns; }))
            return false;
        for (auto& prev : samples.first(i))
            if (prev.rows == s.rows && prev.pipeline == s.pipeline) return false;
        baseline |= s.rows == 1;
    }
    return baseline;
}

// File identifiers and accidental corruption detection. Only sample times
// are persisted, never the selected policy or a connection configuration.
std::uint64_t checksum(std::string_view text) {
    std::uint64_t result = 14695981039346656037ULL;
    for (unsigned char c : text)
        result = (result ^ c) * 1099511628211ULL;
    return result;
}

} // namespace

std::string batch_profile_id(const BatchProfileKey& k) {
    utsname os{};
    uname(&os);
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << AXON_DB_BUILD_ID << ' ' << __VERSION__ << ' ' << os.machine << ' ' << os.release << ' '
      << sizeof(void*) << ' ' << int(k.driver) << ' ' << k.client_version << ' ' << k.server_version << ' '
      << k.storage << ' ' << k.durability << ' ' << k.row_bytes << ' ' << k.clients << ' ' << k.rtt_bucket_us
      << ' ' << k.pipeline << ' ' << k.pipeline_bytes;
    // Limit to the first processor's model fields. Hostnames, serial numbers
    // and changing fields such as clock frequency are outside this identity.
    std::ifstream cpu("/proc/cpuinfo");
    for (std::string line; std::getline(cpu, line) && !line.empty();) {
        if (line.starts_with("model name") || line.starts_with("CPU part") ||
            line.starts_with("CPU implementer"))
            o << ' ' << line;
    }
    return std::to_string(checksum(o.view()));
}

namespace {
std::string encode(std::string_view key, std::span<const BatchSample> samples) {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "AXON-db/1 " << key << ' ' << samples.size() << '\n';
    for (auto& s : samples) {
        o << s.rows << ' ' << s.pipeline << ' ' << s.elapsed_ns.size();
        for (auto t : s.elapsed_ns)
            o << ' ' << t;
        o << '\n';
    }
    const auto digest = checksum(o.view());
    o << digest << '\n';
    return o.str();
}

bool private_dir(const std::filesystem::path& dir) {
    struct stat st{};
    return !dir.empty() && dir.native().find('\0') == std::string::npos && !lstat(dir.c_str(), &st) &&
           S_ISDIR(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 0077);
}

BatchPlan choose(const BatchProfileKey& key, std::span<const BatchSample> samples, BatchPolicy policy,
                 std::size_t pipeline_limit) {
    if (!valid_key(key) || !policy.max_rows || key.row_bytes > policy.max_payload_bytes) return {};
    if (!valid(key, samples)) return {policy.max_p95_ns ? 0u : 1u};
    BatchPlan best;
    long double best_cost{};
    for (const auto& s : samples) {
        if (s.rows > policy.max_rows || s.rows > policy.max_payload_bytes / key.row_bytes ||
            (s.pipeline && s.rows > pipeline_limit))
            continue;
        auto times = s.elapsed_ns;
        std::ranges::sort(times);
        auto n = times.size();
        auto median = std::midpoint(times[(n - 1) / 2], times[n / 2]);
        auto p95 = times[(95 * n + 99) / 100 - 1];
        if (s.rows > 1 && policy.row_interval_ns > (UINT64_MAX - p95) / (s.rows - 1)) continue;
        const auto wait = policy.row_interval_ns * (s.rows - 1);
        if (policy.max_p95_ns && wait + p95 > policy.max_p95_ns) continue;
        const auto total = std::accumulate(times.begin(), times.end(), std::uint64_t{});
        long double cost;
        switch (policy.profile) {
        case Profile::latency:
            cost = wait + p95;
            break;
        case Profile::embedded:
            cost = (wait + p95) * static_cast<long double>(s.rows);
            break;
        case Profile::balanced:
            cost = (static_cast<long double>(median) + p95 + 2.0L * wait) / s.rows;
            break;
        case Profile::throughput:
            cost = static_cast<long double>(total) / (n * s.rows);
            break;
        default:
            return {};
        }
        if (!best.rows || cost < best_cost ||
            (cost == best_cost && std::pair{s.rows, s.pipeline} < std::pair{best.rows, best.pipeline})) {
            best = {s.rows,        s.pipeline, true,
                    median + wait, p95 + wait, 1'000'000'000ULL * s.rows * n / total};
            best_cost = cost;
        }
    }
    return best;
}
} // namespace

BatchPlan select_batch(const BatchProfileKey& key, std::span<const BatchSample> samples, BatchPolicy policy) {
    return choose(key, samples, policy, SIZE_MAX);
}
BatchPlan configure_batch(PoolOptions& options, const BatchProfileKey& key,
                          std::span<const BatchSample> samples, BatchPolicy policy) {
    if (options.driver != key.driver) throw std::invalid_argument("database profile driver mismatch");
    auto plan = choose(key, samples, policy,
                       options.pipeline_bytes == key.pipeline_bytes ? options.pipeline_rows : 0);
    if (options.driver == Driver::postgresql) options.pipeline_rows = plan.pipeline ? plan.rows : 0;
    return plan;
}

std::vector<BatchSample> load_batch_profile(const std::filesystem::path& dir, const BatchProfileKey& k) {
    if (!private_dir(dir) || !valid_key(k)) return {};
    const auto key = batch_profile_id(k);
    auto path = dir / ("axon-db-" + key + ".profile");
    std::string text(limit, '\0');
    int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return {};
    struct stat st{};
    auto count = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() && !(st.st_mode & 0077) &&
                         st.st_size <= static_cast<off_t>(limit)
                     ? read(fd, text.data(), limit)
                     : -1;
    close(fd);
    if (count <= 0 || count != st.st_size) return {};
    text.resize(count);
    std::istringstream in(text);
    in.imbue(std::locale::classic());
    std::string schema, id;
    std::size_t n{};
    if (!(in >> schema >> id >> n) || schema != "AXON-db/1" || id != key || !n || n > 16) return {};
    std::vector<BatchSample> samples(n);
    for (auto& s : samples) {
        std::size_t rounds{};
        if (!(in >> s.rows >> s.pipeline >> rounds) || rounds < 20 || rounds > 256) return {};
        s.elapsed_ns.resize(rounds);
        for (auto& t : s.elapsed_ns)
            if (!(in >> t)) return {};
    }
    if (!valid(k, samples) || encode(key, samples) != text) return {};
    return samples;
}

bool save_batch_profile(const std::filesystem::path& dir, const BatchProfileKey& k,
                        std::span<const BatchSample> samples) {
    if (!private_dir(dir) || !valid(k, samples)) return false;
    const auto key = batch_profile_id(k);
    auto text = encode(key, samples);
    if (text.size() > limit) return false;
    auto path = dir / ("axon-db-" + key + ".profile");
    auto tmp = path.string() + ".XXXXXX";
    int fd = mkostemp(tmp.data(), O_CLOEXEC);
    if (fd < 0) return false;
    const auto bytes = write(fd, text.data(), text.size());
    if (!close(fd) && bytes == static_cast<ssize_t>(text.size()) && !rename(tmp.c_str(), path.c_str()))
        return true;
    unlink(tmp.c_str());
    return false;
}
} // namespace axon::db
