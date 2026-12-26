#pragma once

#include "pool.hpp"

#include <memory_resource>
#include <utility>

namespace axon::memory {

// One thread/request owns the arena. Destroy its users before calling
// reset() or dropping the arena. The upstream never falls back to the heap.
class Arena {
    Buffer storage_;
    std::pmr::monotonic_buffer_resource resource_;
public:
    explicit Arena(Buffer storage)
        : storage_(std::move(storage)),
          resource_(storage_.bytes().data(), storage_.bytes().size(),
                    std::pmr::null_memory_resource()) {}
    [[nodiscard]] std::pmr::memory_resource* resource() & noexcept { return &resource_; }
    void reset() noexcept { resource_.release(); }
};
}  // namespace axon::memory
