#pragma once

#include "batch_view.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace axon::db {

// Each key denotes a complete input row. revision must cover *all* of that
// row's dependencies, including corrections, masks and derived features.
struct RowVersion {
    std::int64_t key{}, revision{};
    bool operator==(const RowVersion&) const = default;
};

// One owner. No hit is valid without a complete, ordered manifest from the
// source snapshot. Never infer a revision from the last returned timestamp.
class SnapshotWindow {
    std::vector<RowVersion> versions_;
    std::vector<float> values_;
    std::size_t columns_;
    std::uint64_t epoch_{};

public:
    SnapshotWindow(std::size_t rows, std::size_t columns) : columns_(columns) {
        if (!rows || !columns || rows > values_.max_size()/columns)
            throw std::invalid_argument("invalid snapshot shape");
        versions_.resize(rows);
        values_.resize(rows*columns);
    }
    void invalidate() noexcept { epoch_ = 0; }
    // Fetch a single contiguous interval covering every miss. On exception
    // discard the caller's staging buffer. Only a complete read replaces the
    // cache. Changing the source/layout/transform epoch forces a full rebuild.
    template<class Load>
    std::size_t refresh(std::uint64_t epoch, std::span<const RowVersion> manifest,
                        std::span<float> output, Load&& load) {
        const auto rows = versions_.size();
        if (!epoch || manifest.size()!=rows || output.size()!=values_.size())
            throw std::invalid_argument("invalid snapshot manifest");
        for (std::size_t i=1; i<rows; ++i)
            if (manifest[i-1].key >= manifest[i].key)
                throw std::invalid_argument("unordered or duplicate snapshot keys");
        std::size_t begin = 0, end = rows;
        if (epoch == epoch_) {
            // Merge the two ordered manifests. Copy adjacent cache hits in
            // one operation, even when the entire window slides by a row.
            begin = rows;
            end = 0;
            std::size_t previous = 0;
            for (std::size_t i = 0; i < rows;) {
                while (previous < rows && versions_[previous].key < manifest[i].key)
                    ++previous;
                const auto first = i, source = previous;
                while (i < rows && previous < rows && versions_[previous] == manifest[i]) {
                    ++previous;
                    ++i;
                }
                if (i != first) {
                    std::copy_n(values_.data() + source * columns_, (i - first) * columns_,
                                output.data() + first * columns_);
                } else {
                    begin = std::min(begin, i);
                    end = ++i;
                }
            }
        }
        if (!end) return 0;
        auto missing = output.subspan(begin*columns_, (end-begin)*columns_);
        std::ranges::fill(missing, std::numeric_limits<float>::quiet_NaN());
        static_assert(std::is_void_v<std::invoke_result_t<Load, std::size_t, std::size_t, std::span<float>>>,
                      "a snapshot loader must throw on failure");
        std::invoke(std::forward<Load>(load), begin, end, missing);
        if (!std::ranges::all_of(missing, [](float value) { return std::isfinite(value); }))
            throw Error("incomplete snapshot refresh", {}, ErrorCode::invalid);
        std::ranges::copy(output, values_.begin());
        std::ranges::copy(manifest, versions_.begin());
        epoch_=epoch;
        return end-begin;
    }
};
} // namespace axon::db
