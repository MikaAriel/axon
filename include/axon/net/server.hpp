#pragma once

#include "config.hpp"
#include "types.hpp"

#include <memory>

namespace axon::bulk {

class Server {
public:
    Server(Config, Handler, const Credentials& = {});
    ~Server();
private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace axon::bulk
