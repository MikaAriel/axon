#pragma once

#include <expected>

namespace axon {

enum class status { invalid, busy, expired, cancelled, unavailable, denied, closed, internal };
enum class delivery { not_sent, uncertain, replied };
struct failure {
    status reason;
    delivery sent;
};
template<class T> using result = std::expected<T, failure>;

}  // namespace axon
