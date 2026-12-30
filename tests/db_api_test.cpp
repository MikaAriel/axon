#include <axon/db.hpp>
#include "../tools/db_pg_fixture.hpp"
#include <array>
#include <source_location>

namespace {
using namespace axon::db;

void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("DB API check at " + std::to_string(loc.line()));
}

template<class E> void rejects(auto fn) {
    try {
        fn();
    } catch (const E&) {
        return;
    }
    throw std::runtime_error("missing DB API rejection");
}

void exercise(const Pool& db) {
    check(db.stats().capacity == 1 && !db.stats().acquisitions);
    db.execute("CREATE TABLE samples(id INTEGER PRIMARY KEY, value REAL NOT NULL)");
    const auto insert = "INSERT INTO samples VALUES (:id, :value)";
    check(db.execute_batch(insert, {{1, 21.5}, {2, 22.0}}) == 2);
    auto result = db.execute("SELECT value FROM samples WHERE id = :id", {{"id", 1}});
    check(!db.stats().checked_out && result.scalar<double>() == 21.5);

    auto count = [&] { return db.execute("SELECT COUNT(*) FROM samples").scalar<int>(); };
    check(count() == 2);
    // Empty reads, SQL NULL, multiple columns and extra rows cannot be mistaken for a value.
    for (auto sql : {"SELECT NULL", "SELECT id FROM samples WHERE id = -1", "SELECT 1,2",
                     "SELECT id FROM samples", "SELECT 'bad'"}) {
        rejects<Error>([&] { (void)db.execute(sql).scalar<int>(); });
    }
    check(!db.execute("SELECT NULL").get(0, 0));
    check(db.execute("SELECT 'ok'").scalar<std::string>() == "ok");
    rejects<std::invalid_argument>([&] { db.execute("SELECT :missing"); });
    check(!db.stats().checked_out);

    // The second row conflicts. The first row must be rolled back too.
    rejects<Error>([&] { db.execute_batch(insert, {{3, 23.0}, {2, 99.0}}); });
    check(count() == 2);
    const std::array<Row, 1> more{Row{3, 23.0}};
    check(db.execute_batch(insert, more) == 1);
    {
        auto tx = db.transaction();
        check(db.stats().checked_out == 1);
        tx.execute("DELETE FROM samples");
        check(tx.execute("SELECT COUNT(*) FROM samples").scalar<int>() == 0);
    }
    check(count() == 3);
    {
        auto tx = db.transaction();
        tx.execute("DELETE FROM samples WHERE id = :id", {{"id", 3}});
        tx.commit();
        check(!db.stats().checked_out);
    }

    std::array<float, 2> values{};
    const std::int64_t keys[]{1, 2};
    const std::string_view names[]{"id", "value"};
    auto input = BatchView::dense(values, 1, keys, names);
    check(input.rows == 2 && input.columns == 1 && input.pitch() == 1);
    {
        auto read = db.acquire().prepare("SELECT id,value FROM samples ORDER BY id");
        read.read_into(input);
        check(values[0] == 21.5f && values[1] == 22.0f);
        const std::int64_t swapped[]{2, 1};
        rejects<Error>([&] { read.read_into(BatchView::dense(values, 1, swapped, names)); });
        read.read_into(input);
    }
    check(!db.stats().checked_out);
    rejects<std::invalid_argument>([&] { (void)BatchView::dense(values, 0); });
    rejects<std::invalid_argument>([&] { (void)BatchView::dense(values, 3); });
    rejects<std::invalid_argument>([&] { (void)BatchView::dense({}, 1); });
    check(count() == 2);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        const auto options = fixture::pg_options(argv[1]);
        exercise(Pool::postgresql(options.dsn));
        rejects<std::invalid_argument>([] { (void)Pool::postgresql(""); });
    } else {
        check(argc == 1);
        exercise(Pool::sqlite(":memory:"));
        rejects<std::invalid_argument>([] { (void)Pool::sqlite(":memory:", 2); });
        rejects<std::invalid_argument>([] { (void)Pool::sqlite(""); });
    }
}
