#include <axon/db/reader.hpp>
#include <climits>
#include <functional>

namespace axon::db {
namespace {
template <class T> bool overlaps(std::span<float> out, std::span<const T> in) {
    if (in.empty()) return false;
    std::less<const void*> before;
    return before(out.data(), in.data() + in.size()) && before(in.data(), out.data() + out.size());
}
} // namespace

BatchView BatchView::dense(std::span<float> values, std::size_t columns,
                           std::span<const std::int64_t> expected_keys,
                           std::span<const std::string_view> names) {
    if (!columns || values.empty() || values.size() % columns)
        throw std::invalid_argument("dense FP32 buffer must contain a whole number of nonempty rows");
    return {values, values.size() / columns, columns, 0, expected_keys, names};
}

void BatchView::validate() const {
    if (!rows || !columns || pitch() < columns || columns > values.size() ||
        rows - 1 > (values.size() - columns) / pitch())
        throw std::invalid_argument("invalid FP32 batch layout");
    if (columns > INT_MAX || expected_keys.size() % rows || key_columns() > INT_MAX - columns ||
        (!names.empty() && names.size() != key_columns() + columns))
        throw std::invalid_argument("invalid batch schema");
    if (overlaps(values, expected_keys) || overlaps(values, names))
        throw std::invalid_argument("batch output overlaps schema");
    for (auto name : names)
        if (name.empty() || name.contains('\0') || overlaps(values, std::span(name)))
            throw std::invalid_argument("invalid batch column name");
}

Reader::Reader(const Pool& pool, std::string_view sql, std::chrono::milliseconds wait)
    : Reader(pool.acquire(wait), sql) {}
Reader::Reader(Connection connection, std::string_view sql) : statement_(connection.prepare(sql)) {
    statement_.batch_reader();
}
void Reader::read_into(BatchView out, const Bindings& bindings) {
    statement_.read_into(out, bindings);
}

Blob pg_int8_array(std::span<const std::int64_t> values) {
    if (values.size() > (INT_MAX - 20) / 12)
        throw std::length_error("PostgreSQL bigint array too large");
    Blob bytes;
    bytes.reserve(values.empty() ? 12 : 20 + values.size() * 12);
    auto put = [&](std::uint32_t value) {
        for (int shift = 24; shift >= 0; shift -= 8)
            bytes.push_back(static_cast<std::byte>((value >> shift) & 255));
    };
    put(values.empty() ? 0 : 1);
    put(0);  // no NULL elements
    put(20); // INT8OID
    if (!values.empty()) {
        put(static_cast<std::uint32_t>(values.size()));
        put(1); // lower bound
        for (auto value : values) {
            put(8);
            put(static_cast<std::uint64_t>(value) >> 32);
            put(static_cast<std::uint32_t>(value));
        }
    }
    return bytes;
}
} // namespace axon::db
