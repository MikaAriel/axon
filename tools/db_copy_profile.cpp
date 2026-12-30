// Disposable PostgreSQL only. Run via tests/db.sh axon_db_copy_profile.
#include "db_pg_fixture.hpp"
#include <axon/db/pg_copy.hpp>
#include <axon/db/trace.hpp>

#include <algorithm>
#include <iostream>
#include <numeric>
#include <sstream>

namespace {
using namespace axon::db;
using namespace std::chrono_literals;
using Clock = trace::Clock;
using Ns = std::uint64_t;
constexpr unsigned rounds = 20;

void check(bool value) {
    if (!value) throw std::runtime_error("COPY benchmark verification failed");
}
Ns ns(Clock::duration elapsed) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}
struct Samples {
    std::vector<Ns> committed, verified;
};

void emit(std::ostream& out, std::vector<Ns> sample, std::size_t rows) {
    check(sample.size() == rounds);
    out << "{\"raw_ns\":[";
    for (std::size_t i = 0; i < sample.size(); ++i) out << (i ? "," : "") << sample[i];
    const auto elapsed = std::accumulate(sample.begin(), sample.end(), Ns{});
    std::sort(sample.begin(), sample.end());
    auto q = [&](unsigned per_mille) { return sample[(per_mille * sample.size() - 1) / 1000]; };
    out << "],\"p50_ns\":" << q(500) << ",\"p95_ns\":" << q(950) << ",\"p99_ns\":" << q(990)
        << ",\"p999_ns\":" << q(999) << ",\"max_ns\":" << sample.back()
        << ",\"rows_per_s\":" << rows * rounds * 1'000'000'000ULL / elapsed << "}";
}
void report(std::ostream& out, Samples& result, std::size_t rows) {
    out << "{\"committed\":";
    emit(out, result.committed, rows);
    out << ",\"verified\":";
    emit(out, result.verified, rows);
    out << "}";
}

void verify(Statement& reader, std::span<const PgObservation> rows) {
    auto stored = reader.execute({{"lo", rows.front().sensor_id}, {"hi", rows.back().sensor_id}});
    check(stored.rows() == static_cast<int>(rows.size()) && stored.columns() == 4);
    for (int i = 0; i < stored.rows(); ++i) {
        const auto& expected = rows[i];
        check(stored.get<std::int64_t>(i, 0) == expected.sensor_id &&
              stored.get<std::int64_t>(i, 1) == expected.sample_ns &&
              stored.get<std::int64_t>(i, 2) == expected.revision &&
              stored.get<double>(i, 3) == expected.value);
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("run via tests/db.sh with no options");
    const auto options = fixture::pg_options(argv[1]);
    auto producer = Pool(options).acquire();
    auto consumer = Pool(options).acquire();
    if (producer.capabilities().batch != Support::native)
        throw std::runtime_error("COPY comparison requires PostgreSQL native pipeline support");
    const auto version = producer.query("SHOW server_version_num").get<int>(0, 0);
    auto prepare = [&](std::string table) {
        producer.query("CREATE TABLE public." + table +
                       "(sensor_id BIGINT PRIMARY KEY,sample_ns BIGINT NOT NULL,"
                       "revision BIGINT NOT NULL,value DOUBLE PRECISION NOT NULL)");
        return consumer.prepare("SELECT sensor_id,sample_ns,revision,value FROM public." + table +
                                " WHERE sensor_id BETWEEN :lo AND :hi ORDER BY sensor_id");
    };
    auto read_a = prepare("probe_pipeline"), read_b = prepare("probe_copy");
    auto batch = producer.prepare("INSERT INTO public.probe_pipeline VALUES(:id,:ns,:rev,:value)");
    PgCopyWriter writer(options, "public", "probe_copy", Clock::now() + 5s);

    std::ostringstream out;
    out << "{\"format\":\"axon.db.copy.v1\",\"postgresql\":" << version
        << ",\"pipeline_rows\":" << options.pipeline_rows << ",\"rounds\":" << rounds
        << ",\"warmups\":2,\"order\":\"alternating_AB_BA\",\"cases\":[";
    std::int64_t key = 0;
    for (std::size_t n : {1, 64, 1024, 4096}) {
        std::vector<PgObservation> data(n);
        std::vector<Row> bound(n, Row(4));
        Samples a, b;
        for (unsigned trial = 0; trial < rounds + 2; ++trial) {
            // Identical immutable input for both paths. Allocation and
            // generation are excluded. Representation conversion is timed.
            for (auto& row : data) {
                ++key;
                row = {key, 1'700'000'000'000'000'000LL + key, key % 7, double(key % 101 - 50) / 16};
            }
            auto run = [&](bool copy) {
                trace::Sample sample;
                const auto start = Clock::now();
                const auto deadline = start + 5s;
                {
                    trace::Scope scope(sample, deadline);
                    if (copy) {
                        const auto written = writer.write(data, deadline);
                        check(written.rows == n && written.bytes == 21 + 50 * n);
                    } else {
                        for (std::size_t i = 0; i < n; ++i) {
                            bound[i][0] = data[i].sensor_id;
                            bound[i][1] = data[i].sample_ns;
                            bound[i][2] = data[i].revision;
                            bound[i][3] = data[i].value;
                        }
                        check(batch.execute_batch(bound) == n);
                    }
                }
                const auto committed = Clock::now();
                verify(copy ? read_b : read_a, data);
                const auto done = Clock::now();
                check(done <= deadline && sample.rows_submitted == n &&
                      sample[trace::Stage::commit].calls == 1);
                const auto syncs = (n + options.pipeline_rows - 1) / options.pipeline_rows;
                check(sample.pipeline_syncs == (copy || n == 1 ? 0 : syncs));
                if (trial >= 2) {
                    auto& result = copy ? b : a;
                    result.committed.push_back(ns(committed - start));
                    result.verified.push_back(ns(done - start));
                }
            };
            run(trial % 2 != 0);
            run(trial % 2 == 0);
        }
        out << (n == 1 ? "" : ",") << "{\"rows\":" << n << ",\"prepared_batch\":";
        report(out, a, n);
        out << ",\"binary_copy\":";
        report(out, b, n);
        out << "}";
    }
    check(consumer.query("SELECT COUNT(*) FROM public.probe_pipeline").get<std::int64_t>(0, 0) == key);
    check(consumer.query("SELECT COUNT(*) FROM public.probe_copy").get<std::int64_t>(0, 0) == key);
    std::cout << out.str() << "],\"verified_rows_per_path_including_warmups\":" << key << "}\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
