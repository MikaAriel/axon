#include <axon/db.hpp>
#include <axon/db/batch_view.hpp>
#include <libpq-fe.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace axon::db {
std::unique_ptr<Session> open_old(const PoolOptions&);
std::unique_ptr<Session> open_new(const PoolOptions&);
void decode_old(PGresult**, const BatchView&);
void decode_new(PGresult**, const BatchView&);
} // namespace axon::db

using namespace axon::db;
using Clock = std::chrono::steady_clock;
using Reply = std::unique_ptr<PGresult, decltype(&PQclear)>;

void check(bool valid) {
    if (!valid) throw std::runtime_error("PostgreSQL comparison failed");
}

// The fixture's generated name is the only accepted connection target.
std::string fixture_dsn(int argc, char** argv) {
    const char* root = std::getenv("AXON_DB_FIXTURE");
    check(argc == 2 && root && std::string_view(argv[1]) == root);
    constexpr std::string_view prefix = "/tmp/axon-db.";
    constexpr std::string_view alphabet = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    std::string_view path(root);
    check(path.starts_with(prefix) && path.size() == prefix.size() + 10 &&
          path.find_first_not_of(alphabet, prefix.size()) == std::string_view::npos);
    return std::string("host=") + root + " port=55439 dbname=postgres";
}

std::string statement(unsigned rows, unsigned columns, bool mixed) {
    const std::string types[] = {"smallint", "integer", "bigint", "real", "double precision"};
    std::string sql = "SELECT cast(i-512 as bigint)";
    for (unsigned j = 0; j < columns; ++j)
        sql += ", cast(i-" + std::to_string(511 + j) + " as " + (mixed ? types[j % 5] : "bigint") + ")";
    return sql + " FROM generate_series(1," + std::to_string(rows) + ") i ORDER BY i";
}

struct SavedRows {
    std::vector<Reply> replies;
    std::vector<PGresult*> records;

    SavedRows(PGconn* connection, const std::string& sql, unsigned count) {
        check(PQsendQueryParams(connection, sql.c_str(), 0, nullptr, nullptr, nullptr, nullptr, 1));
        check(PQsetSingleRowMode(connection));
        while (auto* r = PQgetResult(connection)) {
            replies.emplace_back(r, PQclear);
            if (PQresultStatus(r) == PGRES_SINGLE_TUPLE) records.push_back(r);
            else check(PQresultStatus(r) == PGRES_TUPLES_OK);
        }
        check(records.size() == count);
    }
};

void measure(Connection& a, Connection& b, PGconn* raw, unsigned rows, unsigned cols, bool mixed) {
    const auto sql = statement(rows, cols, mixed);
    auto stmt1 = a.prepare(sql);
    auto stmt2 = b.prepare(sql);
    SavedRows saved(raw, sql, rows);
    std::vector<std::int64_t> keys(rows);
    std::vector<float> output(rows * cols), reference(output.size());
    for (int i = 1; i <= int(rows); ++i) {
        keys[i - 1] = i - 512;
        for (int j = 0; j < int(cols); ++j)
            reference[(i - 1) * cols + j] = float(i - 511 - j);
    }
    auto target = BatchView::dense(output, cols, keys);
    for (bool query : {false, true}) {
        auto run = [&](bool old) {
            std::ranges::fill(output, std::numeric_limits<float>::quiet_NaN());
            const auto start = Clock::now();
            if (query) (old ? stmt1 : stmt2).read_into(target);
            else (old ? decode_old : decode_new)(saved.records.data(), target);
            // Include consumption of every output byte in both intervals.
            check(std::memcmp(output.data(), reference.data(), output.size() * sizeof(float)) == 0);
            return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        };
        for (unsigned i = 0; i < 272; ++i) {
            const bool ab = i % 2 == 0;
            const long long x = run(ab);
            const long long y = run(!ab);
            if (i >= 16)
                std::printf("%u,%u,%s-%s,%u,%s,%lld,%lld\n", rows, cols, query ? "read" : "decode",
                            mixed ? "mixed" : "int8", i - 16, ab ? "AB" : "BA", ab ? x : y, ab ? y : x);
        }
    }
}

int main(int argc, char** argv) {
    const auto dsn = fixture_dsn(argc, argv);
    std::unique_ptr<PGconn, decltype(&PQfinish)> raw(PQconnectdb(dsn.c_str()), PQfinish);
    check(raw && PQstatus(raw.get()) == CONNECTION_OK);
    std::fprintf(stderr, "libpq %d postgres %d\n", PQlibVersion(), PQserverVersion(raw.get()));
    Pool before({.driver = Driver::custom, .dsn = dsn, .factory = open_old});
    Pool after({.driver = Driver::custom, .dsn = dsn, .factory = open_new});
    auto a = before.acquire();
    auto b = after.acquire();
    std::puts("rows,columns,trace,pair,order,old_ns,new_ns");
    for (auto [rows, cols] : {std::pair{64u, 4u}, {1024u, 4u}, {1024u, 16u}})
        for (bool mixed : {false, true}) measure(a, b, raw.get(), rows, cols, mixed);
}
