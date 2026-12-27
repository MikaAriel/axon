#pragma once

#include <axon/db.hpp>
#include <algorithm>
#include <cctype>

namespace axon::db::detail {
struct Sql {
    std::string text;
    std::string verb;
    std::vector<std::string> names;

    Row resolve(const Bindings& values) const {
        Row args;
        args.reserve(names.size());
        for (auto& [key, _] : values)
            if (std::find(names.begin(), names.end(), key) == names.end())
                throw std::invalid_argument("unknown database parameter");
        for (const auto& name : names) {
            const Value* found = nullptr;
            for (auto& [key, v] : values) {
                if (key != name) continue;
                if (found) throw std::invalid_argument("duplicate database parameter");
                found = &v;
            }
            if (!found) throw std::invalid_argument("missing database parameter");
            args.push_back(*found);
        }
        return args;
    }
};

inline bool ident_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
inline bool ident(char c) {
    return ident_start(c) || (c >= '0' && c <= '9');
}

// Preserve SQL bytes except for named placeholders. The native query path
// keeps positional parameters untouched. Never interpolate a bound value.
inline Sql parse(std::string_view s, Driver driver, bool named) {
    using namespace std::literals;
    if (s.contains('\0')) throw std::invalid_argument("embedded NUL in SQL");
    const bool pg = driver == Driver::postgresql;
    const bool mysql = driver == Driver::mysql || driver == Driver::mariadb;
    const bool sqlite = driver == Driver::sqlite;
    const bool dollar = pg || driver == Driver::duckdb;
    Sql out;
    bool first = true, ended = false;
    std::size_t start = 0;
    for (std::size_t i = 0; i < s.size();) {
        char c = s[i];
        auto rest = s.substr(i);
        if (std::isspace(static_cast<unsigned char>(c))) {
            ++i;
            continue;
        }
        if (rest.starts_with("--") || (mysql && c == '#')) {
            i = s.find_first_of(sqlite ? "\n" : "\r\n", i);
            if (i == s.npos) break;
            continue;
        }
        if (rest.starts_with("/*")) {
            if (mysql && (rest.starts_with("/*!") || rest.starts_with("/*M!")))
                throw std::invalid_argument("executable SQL comments are unsupported");
            i += 2;
            unsigned depth = 1;
            while (depth && i < s.size()) {
                if (s.substr(i, 2) == "*/") {
                    --depth;
                    i += 2;
                } else if (dollar && s.substr(i, 2) == "/*") {
                    ++depth;
                    i += 2;
                } else
                    ++i;
            }
            if (depth) throw std::invalid_argument("unterminated SQL comment");
            continue;
        }
        if (ended) throw std::invalid_argument("multiple SQL statements");
        if (first) {
            std::size_t j = i;
            while (j < s.size() && ident(s[j]))
                ++j;
            std::string word(s.substr(i, j - i));
            for (auto& x : word)
                x = static_cast<char>(std::toupper(static_cast<unsigned char>(x)));
            out.verb = word;
            if (pg && word == "COPY") throw std::invalid_argument("COPY requires a separate protocol");
            for (auto kw : {"BEGIN"sv, "END"sv, "START"sv, "COMMIT"sv, "ROLLBACK"sv, "SAVEPOINT"sv,
                            "RELEASE"sv, "ABORT"sv, "PREPARE"sv, "DISCARD"sv, "DEALLOCATE"sv})
                if (word == kw) throw std::invalid_argument("reserved SQL command");
            if (word.empty() && c != '(') throw std::invalid_argument("expected SQL statement");
            first = false;
        }
        if (c == ';') {
            ended = true;
            ++i;
            continue;
        }
        if (c == '\'' || c == '"' || c == '\x60' || (sqlite && c == '[')) {
            const char end = c == '[' ? ']' : c;
            const bool escape =
                mysql || (dollar && i && (s[i - 1] == 'E' || s[i - 1] == 'e') && (i < 2 || !ident(s[i - 2])));
            bool closed = false;
            for (++i; i < s.size();) {
                auto ch = s[i++];
                if (escape && ch == '\\' && i < s.size()) {
                    ++i;
                    continue;
                }
                if (ch != end) continue;
                if (i < s.size() && s[i] == end && end != ']') {
                    ++i;
                    continue;
                }
                closed = true;
                break;
            }
            if (!closed) throw std::invalid_argument("unterminated SQL quotation");
            continue;
        }
        if (dollar && c == '$' && (i == 0 || !ident(s[i - 1]))) {
            auto j = i + 1;
            if (j < s.size() && ident_start(s[j]))
                while (j < s.size() && ident(s[j]))
                    ++j;
            if (j < s.size() && s[j] == '$') {
                auto tag = s.substr(i, j + 1 - i);
                auto pos = s.find(tag, j + 1);
                if (pos == s.npos) throw std::invalid_argument("unterminated SQL dollar quote");
                i = pos + tag.size();
                continue;
            }
            if (named && j < s.size() && std::isdigit(static_cast<unsigned char>(s[j])))
                throw std::invalid_argument("use named parameters");
        }
        if (rest.starts_with("::")) {
            i += 2;
            continue;
        }
        if (named && c == ':' && i + 1 < s.size() && ident_start(s[i + 1])) {
            auto j = i + 2;
            while (j < s.size() && ident(s[j]))
                ++j;
            out.names.emplace_back(s.substr(i + 1, j - i - 1));
            out.text.append(s.substr(start, i - start));
            if (pg) {
                out.text += '$';
                out.text += std::to_string(out.names.size());
            } else
                out.text += '?';
            start = i = j;
            continue;
        }
        if (named && !pg && (c == '?' || (sqlite && (c == '$' || c == '@'))))
            throw std::invalid_argument("use named parameters");
        ++i;
    }
    if (first) throw std::invalid_argument("missing SQL statement");
    out.text.append(s.substr(start));
    return out;
}
} // namespace axon::db::detail
