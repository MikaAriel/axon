#pragma once

#include <axon/memory/pool.hpp>

#include <cstdio>
#include <new>

namespace axon::memory::detail {

// Preserve the reservation size and context without allocating a string on OOM.
class ReservationFailure final : public std::bad_alloc {
    std::size_t bytes_;
    char message_[128]{};
public:
    ReservationFailure(const char* item, std::size_t bytes) noexcept : bytes_(bytes) { identify(item); }
    void identify(const char* item) noexcept {
        std::snprintf(message_, sizeof(message_), "AXON %s reservation failed (%zu payload bytes)",
                      item, bytes_);
    }
    const char* what() const noexcept override { return message_; }
};

inline Pool reserve_pool(const char* item, std::span<const SizeClass> classes,
                         bool local = false, std::shared_ptr<MemoryBudget> budget = {}) try {
    return local ? Pool::local(classes, std::move(budget)) : Pool(classes, std::move(budget));
} catch (ReservationFailure& e) {
    e.identify(item);
    throw;
}

}  // namespace axon::memory::detail
