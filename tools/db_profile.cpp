// This tool accepts only a fresh local SQLite file or tests/db.sh's isolated
// PostgreSQL cluster. It never accepts a DSN or an existing database file.
#include <axon/db.hpp>
#include <axon/db/profile.hpp>
#ifdef AXON_WITH_POSTGRESQL
#include <libpq-fe.h>
#endif
#ifdef AXON_WITH_SQLITE
#include <sqlite3.h>
#endif

#include <algorithm>
#include <limits>
#include <string_view>
#include <iostream>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

namespace {
using namespace axon::db;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
struct Options {
    std::optional<Driver> driver;
    std::string pg_fixture;
    fs::path directory;
    BatchPolicy policy;
    unsigned rounds{24};
    bool retune{}, cache_only{};
    std::string_view profile_name{"balanced"};
};

void check(bool valid) {
    if (!valid) throw std::runtime_error("invalid database profiler configuration or result");
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto next = [&]() -> std::string_view {
            check(++i < argc);
            return argv[i];
        };
        auto number = [&](std::uint64_t max = SIZE_MAX) {
            auto s = next();
            std::uint64_t n{};
            auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
            check(ec == std::errc{} && end == s.data() + s.size() && n <= max);
            return n;
        };
        if (arg == "--driver") {
            auto d = next();
            check(!o.driver && (d == "sqlite" || d == "postgresql"));
            o.driver = d == "sqlite" ? Driver::sqlite : Driver::postgresql;
        } else if (arg == "--profile") {
            auto p = next();
            o.profile_name = p;
            if (p == "balanced")
                o.policy.profile = axon::Profile::balanced;
            else if (p == "embedded")
                o.policy.profile = axon::Profile::embedded;
            else if (p == "throughput")
                o.policy.profile = axon::Profile::throughput;
            else if (p == "latency")
                o.policy.profile = axon::Profile::latency;
            else
                check(false);
        } else if (arg == "--cache-dir")
            o.directory = next();
        else if (arg == "--cache-only")
            o.cache_only = true;
        else if (arg == "--retune")
            o.retune = true;
        else if (arg == "--rounds") {
            o.rounds = number(256);
            check(o.rounds >= 20);
        } else if (arg == "--max-rows")
            o.policy.max_rows = number(256);
        else if (arg == "--budget-bytes")
            o.policy.max_payload_bytes = number();
        else if (arg == "--p95-us")
            o.policy.max_p95_ns = number(UINT64_MAX / 1000) * 1000;
        else if (arg == "--row-interval-us")
            o.policy.row_interval_ns = number(UINT64_MAX / 1000) * 1000;
        else if (arg.starts_with("/tmp/axon-db.") && i == argc - 1)
            o.pg_fixture = arg;
        else
            check(false);
    }
    if (!o.driver && !o.pg_fixture.empty()) o.driver = Driver::postgresql;
    check(o.driver.has_value() && !(*o.driver == Driver::sqlite && !o.pg_fixture.empty()));
    check(!(o.retune && o.cache_only) && (!o.cache_only || !o.directory.empty()));
    return o;
}

struct Scratch {
    fs::path dir;
    explicit Scratch(const Options& o) {
        if (*o.driver == Driver::sqlite) {
            char path[] = "/tmp/axon-sqlite.XXXXXXXXXX";
            check(mkdtemp(path));
            dir = path;
        } else {
            struct stat st{};
            auto tail = std::string_view(o.pg_fixture).substr(std::string_view("/tmp/axon-db.").size());
            check(tail.size() == 10 &&
                  tail.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789") ==
                      tail.npos);
            check(!lstat(o.pg_fixture.c_str(), &st) && S_ISDIR(st.st_mode) && st.st_uid == geteuid() &&
                  !(st.st_mode & 0077));
        }
    }
    ~Scratch() {
        std::error_code ignored;
        if (!dir.empty()) fs::remove_all(dir, ignored);
    }
};

BatchProfileKey inspect(const PoolOptions& opts, const Options& o, Connection& c) {
    BatchProfileKey k{.driver = opts.driver, .row_bytes = 16};
    struct stat st{};
    struct statfs fsinfo{};
    check(!stat("/tmp", &st) && !statfs("/tmp", &fsinfo));
    k.storage = (std::uint64_t(st.st_dev) << 32) ^ std::uint64_t(fsinfo.f_type);
    if (opts.driver == Driver::postgresql) {
#ifdef AXON_WITH_POSTGRESQL
        auto r = c.query("SELECT current_setting('data_directory'), current_setting('listen_addresses'), "
                         "current_setting('server_version_num'), current_setting('fsync'), "
                         "current_setting('synchronous_commit'), current_setting('full_page_writes')");
        check(r.get(0, 0) == o.pg_fixture + "/data" && r.get(0, 1) == "" && r.get(0, 3) == "on" &&
              r.get(0, 4) == "on" && r.get(0, 5) == "on");
        k.client_version = PQlibVersion();
        k.server_version = r.get<std::uint64_t>(0, 2);
        k.durability = 1;
        k.pipeline = c.capabilities().batch == Support::native;
        k.pipeline_bytes = opts.pipeline_bytes;
#else
        (void)o;
        check(false);
#endif
    } else {
#ifdef AXON_WITH_SQLITE
        // The driver disallows user PRAGMAs. Fingerprint the linked SQLite
        // build (including its default synchronous policy) and WAL setting.
        k.client_version = k.server_version = sqlite3_libversion_number();
        k.durability = opts.sqlite_wal ? 2 : 1;
        for (int i = 0; auto flag = sqlite3_compileoption_get(i); ++i)
            for (unsigned char ch : std::string_view(flag))
                k.durability = k.durability * 131 + ch;
#else
        check(false);
#endif
    }
    (void)c;
    return k;
}

std::vector<BatchSample> measure(PoolOptions options, Connection& enabled, bool native, unsigned rounds) {
    enabled.query("CREATE TABLE axon_probe(id BIGINT PRIMARY KEY, value BIGINT NOT NULL)");
    const char* sql = "INSERT INTO axon_probe(id,value) VALUES(:id,:value)";
    auto appender = enabled.prepare(sql);
    std::optional<Statement> serial;
    if (native) {
        options.pipeline_rows = 0;
        serial = Pool(options).acquire().prepare(sql);
    }
    std::vector<BatchSample> samples;
    for (std::size_t count : {1, 4, 16, 64, 256}) {
        samples.push_back({count, false, {}});
        if (count > 1 && native) samples.push_back({count, true, {}});
    }
    std::int64_t id = 0;
    std::vector<Row> inputs(256, Row(2));
    for (unsigned round = 0; round <= rounds; ++round) {
        for (std::size_t index = 0; index < samples.size(); ++index) {
            auto& s =
                samples[((round % 2 ? index : samples.size() - 1 - index) + round / 2) % samples.size()];
            auto& statement = serial && !s.pipeline ? *serial : appender;
            auto rows = std::span(inputs).first(s.rows);
            for (auto& row : rows) {
                row[0] = id;
                row[1] = id * 7;
                ++id;
            }
            auto start = Clock::now();
            auto written = statement.execute_batch(rows);
            auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            check(written == s.rows && elapsed > 0);
            if (round) s.elapsed_ns.push_back(elapsed);
        }
    }
    auto cursor = enabled.cursor("SELECT id,value FROM axon_probe ORDER BY id");
    Row row;
    for (std::int64_t i = 0; i < id; ++i) {
        check(cursor.next(row) && row.size() == 2 && detail::convert<std::int64_t>(row[0]) == i &&
              detail::convert<std::int64_t>(row[1]) == i * 7);
    }
    check(!cursor.next(row));
    return samples;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "axon_db_profile --driver sqlite [options]\n"
                     "bash tests/db.sh build/axon_db_profile [options]\n"
                     "--profile balanced|embedded|latency|throughput --rounds 20..256\n"
                     "--max-rows N --budget-bytes N --p95-us N --row-interval-us N\n"
                     "Limits constrain selection. Each probe still measures through 256 rows.\n"
                     "The byte budget covers logical input only (two 64-bit integers per row).\n"
                     "--cache-dir PRIVATE_DIRECTORY [--cache-only | --retune]\n";
        return 0;
    }
    const auto o = parse(argc, argv);
    check(available(*o.driver));
    Scratch scratch(o);
    PoolOptions options{.driver = *o.driver};
    if (*o.driver == Driver::sqlite) {
        options.database = (scratch.dir / "fixture.sqlite").string();
        options.sqlite_wal = true;
    } else {
        options.dsn = "host=" + o.pg_fixture + " port=55439 dbname=postgres";
        options.pipeline_rows = 256;
    }
    auto c = Pool(options).acquire();
    const auto key = inspect(options, o, c);
    auto samples = o.retune ? std::vector<BatchSample>{} : load_batch_profile(o.directory, key);
    if (std::ranges::any_of(samples, [&](auto& s) { return s.elapsed_ns.size() != o.rounds; }))
        samples.clear();
    const char* cache = o.directory.empty() ? "disabled" : samples.empty() ? "miss" : "hit";
    if (samples.empty() && !o.cache_only) {
        samples = measure(options, c, key.pipeline, o.rounds);
        if (!o.directory.empty())
            cache = save_batch_profile(o.directory, key, samples) ? "written" : "unavailable";
    }
    const auto plan = configure_batch(options, key, samples, o.policy);
    std::cout << std::boolalpha << R"({"schema":"axon.db.profile.v1","driver":")"
              << (*o.driver == Driver::sqlite ? "sqlite" : "postgresql") << R"(","profile":")"
              << o.profile_name << R"(","id":")" << batch_profile_id(key) << R"(","cache":")" << cache
              << R"(","client_version":)" << key.client_version << R"(,"server_version":)"
              << key.server_version << R"(,"row_bytes":)" << key.row_bytes << R"(,"storage":")" << key.storage
              << R"(","durability":")" << key.durability << '"' << R"(,"clients":)" << key.clients
              << R"(,"rtt_bucket_us":)" << key.rtt_bucket_us << R"(,"native_pipeline":)" << key.pipeline
              << R"(,"pipeline_bytes":)" << key.pipeline_bytes << R"(,"max_rows":)" << o.policy.max_rows
              << R"(,"rounds":)" << o.rounds << R"(,"max_payload_bytes":)" << o.policy.max_payload_bytes
              << R"(,"max_p95_ns":)" << o.policy.max_p95_ns << R"(,"row_interval_ns":)"
              << o.policy.row_interval_ns << R"(,"selected":{"rows":)" << plan.rows << R"(,"pipeline":)"
              << plan.pipeline << R"(,"measured":)" << plan.measured << R"(,"rows_per_second":)"
              << plan.rows_per_second << R"(,"median_ns":)" << plan.median_ns << R"(,"p95_ns":)"
              << plan.p95_ns << R"(},"samples":[)";
    bool first = true;
    for (auto& s : samples) {
        if (!first) std::cout << ',';
        first = false;
        std::cout << R"({"rows":)" << s.rows << R"(,"pipeline":)" << s.pipeline << R"(,"elapsed_ns":[)";
        for (std::size_t i = 0; i < s.elapsed_ns.size(); ++i)
            std::cout << (i ? "," : "") << s.elapsed_ns[i];
        std::cout << "]}";
    }
    std::cout << "]}\n";
    return plan.rows ? 0 : 2;
} catch (const std::exception&) {
    std::cerr << "Database profiling failed. Check driver availability and --help.\n";
    return 1;
}
