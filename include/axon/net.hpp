#pragma once

#include "net/policy.hpp"
#include "net/discovery.hpp"
#include "net/config.hpp"
#include "net/types.hpp"
#ifdef AXON_HAS_LOCAL
#include "net/local.hpp"
#endif
#ifdef AXON_HAS_BULK
#include "net/peer.hpp"
#include "net/server.hpp"
#endif
