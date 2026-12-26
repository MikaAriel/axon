#pragma once

#include <axon/hardware.hpp>

#include <iosfwd>

namespace axon::hardware::detail {

void read_cgroup_limits(Profile&, std::istream& membership, std::istream& mountinfo,
                        int watch_fd = -1);

}  // namespace axon::hardware::detail
