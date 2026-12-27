#pragma once
#include <axon/device.hpp>
#include <span>
#include <string_view>

namespace axon::device::detail {
struct Rule {
    std::string_view target, key;
    Profile profile;
    unsigned precision, side, depth, queue;
    std::string_view runtime_build, math_build;
};
Recommendation resolve(const hardware::Profile&, const Request&, std::span<const Rule>);
} // namespace axon::device::detail
