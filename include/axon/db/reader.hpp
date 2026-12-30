#pragma once

#include "../db.hpp"
#include "batch_view.hpp"

namespace axon::db {

// One exclusive pool slot and one prepared SELECT/VALUES for this reader's
// lifetime. Use one reader per worker and trusted SQL with read-only privileges.
// Acquisition timeout covers waiting for a slot, not opening a connection.
class Reader {
    Statement statement_;

public:
    Reader(const Pool& pool, std::string_view sql,
           std::chrono::milliseconds wait = std::chrono::seconds(5));
    Reader(Connection connection, std::string_view sql);

    // Exact, nonempty shape. Only SQLite integer/real or PostgreSQL
    // int2/int4/int8/float4/float8 features are accepted. NULL, nonfinite
    // values and FP32 overflow are errors. Discard ALL output on failure.
    void read_into(BatchView out, const Bindings& bindings = {});
};

// A binary parameter for e.g. WHERE id = ANY(:ids::bigint[]).
// A one-dimensional ordered list, with duplicates preserved. Empty input
// produces the PostgreSQL empty array (zero dimensions), never a SQL NULL.
[[nodiscard]] Blob pg_int8_array(std::span<const std::int64_t> values);

} // namespace axon::db
