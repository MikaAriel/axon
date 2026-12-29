#pragma once

#include <charconv>
#include <climits>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cli {

inline bool help(int argc, char** argv) {
    return argc==2 && (std::string_view(argv[1])=="--help" || std::string_view(argv[1])=="-h");
}

template<class T>
T integer(std::string_view key, std::string_view text, T low, T high) {
    T value{};
    const auto end=text.data()+text.size();
    const auto p=std::from_chars(text.data(),end,value);
    if (p.ptr!=end || p.ec!=std::errc{} || value<low || value>high)
        throw std::invalid_argument("option "+std::string(key)+" expects an integer in ["+
                                    std::to_string(low)+", "+std::to_string(high)+"]");
    return value;
}

// Parse only the option tail. The caller handles each tool's positional files.
class Arguments {
    int argc_, next_;
    char** argv_;
    std::set<std::string_view> seen_;
    std::string_view key_, token_;

    void mark(std::string_view key) {
        if (!seen_.insert(key).second)
            throw std::invalid_argument("duplicate option "+std::string(key));
    }
public:
    Arguments(int argc, char** argv, int first) : argc_(argc), next_(first), argv_(argv) {}

    bool positional() const {
        return next_<argc_ && !std::string_view(argv_[next_]).starts_with("--");
    }
    int legacy(std::string_view key, int low, int high) {
        if (!positional()) throw std::invalid_argument("missing positional value for "+std::string(key));
        mark(key);
        return integer(key,argv_[next_++],low,high);
    }
    bool seen(std::string_view key) const { return seen_.contains(key); }
    bool next() {
        if (next_>=argc_) return false;
        token_=argv_[next_++];
        if (!token_.starts_with("--"))
            throw std::invalid_argument("unexpected positional argument after options, see --help");
        key_=token_.substr(0,token_.find('='));
        mark(key_);
        return true;
    }
    std::string_view key() const { return key_; }
    [[noreturn]] void unknown() const {
        throw std::invalid_argument("unknown option "+std::string(key_)+", see --help");
    }
    bool flag(std::string_view key) const {
        if (key_!=key) return false;
        if (token_!=key_) throw std::invalid_argument("option "+std::string(key)+" takes no value");
        return true;
    }
    std::string_view value() {
        std::string_view text;
        if (token_!=key_) {
            text=token_.substr(key_.size()+1);
            token_=key_;
        } else if (positional()) {
            text=argv_[next_++];
        }
        if (text.empty()) throw std::invalid_argument("missing value for option "+std::string(key_));
        return text;
    }
    template<class T>
    T number(T low, T high=std::numeric_limits<T>::max()) {
        return integer(key_,value(),low,high);
    }
    int device(int high=INT_MAX) {
        const auto text=value();
        if (text=="cpu" || text=="-1") return -1;
        const auto ordinal=text.starts_with("cuda:") ? text.substr(5) : text;
        if (ordinal.empty() || ordinal.find_first_not_of("0123456789")!=ordinal.npos)
            throw std::invalid_argument("--device expects cpu or cuda:N with a nonnegative ordinal");
        return integer(key_,ordinal,0,high);
    }
    std::string_view digest() {
        const auto text=value();
        if (text.size()!=64 || text.find_first_not_of("0123456789abcdef")!=text.npos)
            throw std::invalid_argument("option "+std::string(key_)+" expects 64 lowercase SHA-256 hex digits");
        return text;
    }
};

} // namespace cli
