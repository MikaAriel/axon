#pragma once
#include "../db.hpp"
#include "../array.hpp"

namespace axon::db {

struct ArrayBatch {
    Array data;
    bool more{};
};

// Acquire before consuming the cursor. Only completed rows become visible.
// Nulls are rejected. For nullable data use Cursor::query_into with validity.
inline std::expected<ArrayBatch, status> query_array(Cursor& cursor, const ArrayContext& arrays,
                                                     const memory::Pool& pool, std::size_t rows,
                                                     std::size_t columns) {
    if (!rows || !columns || rows > SIZE_MAX / sizeof(double) / columns)
        return std::unexpected(status::invalid);
    const auto count = rows * columns;
    auto buffer = pool.try_acquire(count * sizeof(double));
    if (!buffer) return std::unexpected(buffer.error());
    auto owner = std::allocate_shared<memory::Buffer>(
        memory::BudgetAllocator<memory::Buffer>{arrays.managed_budget()}, std::move(*buffer));
    auto ptr = ::new (owner->bytes().data()) double[count];
    auto read = cursor.query_into({ptr, count}, columns);
    if (!read.rows) return ArrayBatch{};
    ArrayDescriptor desc{ptr, read.rows * columns * sizeof(double), read.rows, columns, columns, 64, 0, -1,
                         0};
    return ArrayBatch{arrays.borrow(desc, std::move(owner)), read.more};
}
} // namespace axon::db
