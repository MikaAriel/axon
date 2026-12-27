#include <axon/db.hpp>
#include <limits>

namespace axon::db {
namespace {
class Flat final : public detail::Rows {
    int columns_;
    Row cells_;

public:
    Flat(int columns, Row cells) : columns_(columns), cells_(std::move(cells)) {
        if (columns < 0 || (!columns && !cells_.empty()) ||
            (columns && (cells_.size() % columns || cells_.size() / columns > INT32_MAX)))
            throw std::invalid_argument("invalid database result shape");
    }
    int rows() const noexcept override { return columns_ ? static_cast<int>(cells_.size() / columns_) : 0; }
    int columns() const noexcept override { return columns_; }
    Value value(int r, int c) const override { return cells_[std::size_t(r) * columns_ + c]; }
};
class Buffered final : public RowStream {
    Result data_;
    int pos_{};

public:
    explicit Buffered(Result r) : data_(std::move(r)) {}
    bool next(Row& row) override {
        if (pos_ == data_.rows()) return false;
        row.clear();
        for (int i = 0; i < data_.columns(); ++i)
            row.push_back(data_.value(pos_, i));
        ++pos_;
        return true;
    }
};
class Repeated final : public Prepared {
    Session& session_;
    std::string sql_;

public:
    Repeated(Session& session, std::string_view sql) : session_(session), sql_(sql) {}
    Result execute(std::span<const Value> values) override { return session_.query(sql_, values); }
};
} // namespace

std::optional<std::string> detail::Rows::text(int r, int c) const {
    auto cell = value(r, c);
    if (auto s = std::get_if<std::string>(&cell)) return std::move(*s);
    if (auto n = std::get_if<std::int64_t>(&cell)) return std::to_string(*n);
    if (auto d = std::get_if<double>(&cell)) {
        char buf[64];
        auto end = std::to_chars(buf, buf + sizeof(buf), *d);
        if (end.ec != std::errc{}) throw Error("database numeric conversion failed");
        return std::string(buf, end.ptr);
    }
    if (auto b = std::get_if<Blob>(&cell))
        return b->empty() ? std::string{} : std::string(reinterpret_cast<const char*>(b->data()), b->size());
    return std::nullopt;
}
Result::Result(int columns, Row cells, std::uint64_t affected)
    : Result(std::make_shared<Flat>(columns, std::move(cells)), affected) {}
Result::Result(std::shared_ptr<const detail::Rows> data, std::uint64_t affected)
    : data_(std::move(data)), affected_(affected) {
    if (!data_) throw std::invalid_argument("missing result storage");
}
int Result::rows() const noexcept {
    return data_->rows();
}
int Result::columns() const noexcept {
    return data_->columns();
}
std::uint64_t Result::affected() const {
    return affected_;
}
void Result::check(int r, int c) const {
    if (r < 0 || c < 0 || r >= rows() || c >= columns()) throw std::out_of_range("database result index");
}
Value Result::value(int r, int c) const {
    check(r, c);
    return data_->value(r, c);
}
std::optional<std::string> Result::get(int r, int c) const {
    check(r, c);
    return data_->text(r, c);
}

std::unique_ptr<Prepared> Session::prepare(std::string_view sql) {
    return std::make_unique<Repeated>(*this, sql);
}
std::unique_ptr<RowStream> Session::stream(std::string_view sql, std::span<const Value> params) {
    return std::make_unique<Buffered>(query(sql, params));
}
std::uint64_t Prepared::batch(std::span<const Row> rows) {
    std::uint64_t n = 0;
    for (auto& row : rows) {
        auto count = execute(row).affected();
        if (count > UINT64_MAX - n) throw Error("database affected count overflow");
        n += count;
    }
    return n;
}
} // namespace axon::db
