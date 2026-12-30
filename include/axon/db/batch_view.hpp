#pragma once

#include "driver.hpp"

namespace axon::db {

// A single, caller-owned FP32 staging buffer. Keep it private until the
// complete read succeeds. A failed read may have modified any feature cell.
struct BatchView {
    std::span<float> values;
    std::size_t rows{}, columns{};
    std::size_t stride{}; // In floats. Zero means a contiguous matrix.

    // Optionally require K exact leading integers per source row, e.g. an
    // identifier, timestamp and snapshot revision. These are verified in
    // order and never converted to FP32. Names cover keys AND features.
    std::span<const std::int64_t> expected_keys{};
    std::span<const std::string_view> names{};

    // Use the entire output span. Padded layouts still use the explicit fields.
    [[nodiscard]] static BatchView dense(std::span<float> values, std::size_t columns,
                                         std::span<const std::int64_t> expected_keys = {},
                                         std::span<const std::string_view> names = {});

    std::size_t pitch() const noexcept { return stride ? stride : columns; }
    std::size_t key_columns() const noexcept { return rows ? expected_keys.size() / rows : 0; }
    void validate() const;
};

// Opt-in extension. Existing third-party Prepared implementations retain
// their ABI and are rejected explicitly on the native decoding path.
class BatchPrepared : public Prepared {
    friend class Statement;
    virtual void read_into(std::span<const Value> args, const BatchView& out) = 0;
};

} // namespace axon::db
