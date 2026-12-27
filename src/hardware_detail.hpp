#pragma once

#include <axon/hardware.hpp>

#include <iosfwd>
#include <filesystem>

namespace axon::hardware::detail {

std::vector<std::string> read_compatible(std::istream&);
void read_cache(Profile&, const std::filesystem::path&, long (*query)(int));

void read_cgroup_limits(Profile&, std::istream& membership, std::istream& mountinfo,
                        int watch_fd = -1);

}  // namespace axon::hardware::detail
