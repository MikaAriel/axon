#pragma once

#include "../core.hpp"
#include "../memory.hpp"
#include "policy.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <string>

namespace axon::bulk {

struct Credentials {
    // PEM strings provided by the application. TCP requires mutual TLS.
    std::string ca, certificate, key;
};

// Input is borrowed only for this call. The network handler can run concurrently.
using Handler = std::function<std::uint64_t(context, Bytes)>;

struct Receipt {
    net::route path;
    std::size_t bytes;
    std::uint64_t reply;
};
using Pending = std::future<result<Receipt>>;

}  // namespace axon::bulk
