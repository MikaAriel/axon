#pragma once

#include "features.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace axon::discovery {
struct Service {
    std::string name;
    std::string interface;
    // Use the same local TCP service type for the announcer and watcher.
    std::string service = "_axon-bulk._tcp.local.";
};
#ifdef AXON_HAS_BULK
void validate_service(const Service&);

// Only address candidates are supplied by discovery. A consumer must still
// authenticate the endpoint and verify the requested application protocol.
using Changed = std::function<void(std::optional<std::string>)>;

class Announcer {
public:
    Announcer(Service, const std::string& target);
    ~Announcer();
private:
    struct State;
    std::unique_ptr<State> state_;
};

class Watcher {
public:
    // Called from the discovery thread. Do not block or destroy this object
    // inside the callback. nullopt withdraws the previously reported address.
    Watcher(Service, Changed);
    ~Watcher();
private:
    struct State;
    std::unique_ptr<State> state_;
};
#endif
}  // namespace axon::discovery
