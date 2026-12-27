#include <axon/net.hpp>

#ifndef AXON_HAS_BULK
#error "axon::net must expose the transport"
#endif
#if defined(AXON_HAS_LOCAL) || defined(AXON_HAS_DB) || defined(AXON_HAS_SHM_SLOTS)
#error "Linking only axon::net must not enable unrelated components"
#endif

int main() {
    axon::bulk::Config config;
    config.target = "sdk";
    axon::bulk::validate(config);
}
