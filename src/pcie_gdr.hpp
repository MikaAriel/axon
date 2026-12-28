#pragma once

#include "pcie_wc.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>

#ifdef AXON_WITH_GDRCOPY
#include <gdrapi.h>
#endif

namespace axon::detail::pcie {

// One externally serialized owner per exclusive, live CUDA allocation. The
// caller drains preceding GPU work, submits dependent work through CUDA after
// CPU stores, and closes this mapping before freeing the allocation.
class Gdr {
public:
    Gdr() = default;
    Gdr(const Gdr&) = delete;
    Gdr& operator=(const Gdr&) = delete;
    Gdr(Gdr&&) = delete;
    Gdr& operator=(Gdr&&) = delete;
    ~Gdr() { close(); }

#ifdef AXON_WITH_GDRCOPY
    bool prepare(std::uintptr_t gpu, std::size_t bytes, std::size_t budget) noexcept {
        static_assert(GPU_PAGE_SIZE == 64 * 1024);
        static_assert(sizeof(gpu) <= sizeof(unsigned long));
        if (copy_failed_ || close_failed_) return false;
        if (!gpu || !bytes || gpu % GPU_PAGE_SIZE || bytes % GPU_PAGE_SIZE || bytes > max_ - gpu)
            return reject("invalid_gpu_range");
        if (bytes > budget) return reject("bar_budget_exceeded");
        if (context_) {
            if (gpu_ == gpu && bytes_ == bytes) return true;
            return reject("allocation_changed");
        }

        // GDRCopy maintains process-wide counters. Do not hold two live
        // mappings in this component or block waiting for another owner.
        if (leased_.test_and_set(std::memory_order_acquire)) return reject("gdr_busy");
        context_ = gdr_open();
        if (!context_) {
            leased_.clear(std::memory_order_release);
            return reject("gdr_open_failed");
        }
        if (gdr_pin_buffer(context_, gpu, bytes, 0, 0, &handle_))
            return reject("gdr_pin_failed");
        pinned_ = true;
        // A failed gdr_map can still set its out pointer. Only a successful
        // map creates an obligation to unmap the original address and size.
        if (gdr_map(context_, handle_, &base_, bytes)) return reject("gdr_map_failed");
        bytes_ = bytes;
        const auto cpu = reinterpret_cast<std::uintptr_t>(base_);
        if (!base_ || cpu % wc::line || bytes > max_ - cpu) return reject("invalid_cpu_range");

        gdr_info_v2_t info{};
        if (gdr_get_info_v2(context_, handle_, &info)) return reject("gdr_info_failed");
        if (!info.mapped || !info.wc_mapping || info.mapping_type != GDR_MAPPING_TYPE_WC)
            return reject("wc_mapping_required");
        // The DMA-BUF backend may report the OS page size. Require exact
        // coverage with zero offset even when it is smaller than a GPU page.
        if (info.va != gpu || info.mapped_size != bytes ||
            info.page_size < 4096 || GPU_PAGE_SIZE % info.page_size)
            return reject("mapping_range_mismatch");
        gpu_ = gpu;
        reason_ = "ready";
        return true;
    }

    bool available() const noexcept { return gpu_ && !copy_failed_; }
    const char* reason() const noexcept { return reason_; }

    // Only zero permits DMA fallback. An attempted copy can fail after
    // partial writes, so latch the failure and never replay that transfer.
    int write(Store store, const void* src, std::size_t bytes) noexcept {
        if (copy_failed_) return -1;
        if (!available() || !src || !bytes || bytes > bytes_) return 0;
        const auto s = reinterpret_cast<std::uintptr_t>(src);
        const auto d = reinterpret_cast<std::uintptr_t>(base_);
        if (bytes > max_ - s || (s < d + bytes_ && s + bytes > d)) return 0;
        if (store != Store::library) return stream(store, base_, src, bytes) ? 1 : 0;
        if (!gdr_copy_to_mapping(handle_, base_, src, bytes)) return 1;
        reason_ = "gdr_copy_failed";
        copy_failed_ = true;
        return -1;
    }

    bool close() noexcept {
        if (!context_) return !close_failed_;
        // Unpin and close can consume their handles even on failure. Attempt
        // every cleanup step once and preserve failure across repeated close.
        if (bytes_ && gdr_unmap(context_, handle_, base_, bytes_)) close_failed_ = true;
        if (pinned_ && gdr_unpin_buffer(context_, handle_)) close_failed_ = true;
        if (gdr_close(context_)) close_failed_ = true;
        context_ = nullptr;
        leased_.clear(std::memory_order_release);
        pinned_ = false;
        base_ = nullptr;
        bytes_ = 0;
        gpu_ = 0;
        if (close_failed_) reason_ = "gdr_cleanup_failed";
        else if (!copy_failed_) reason_ = "closed";
        return !close_failed_;
    }

private:
    bool reject(const char* reason) noexcept {
        if (close()) reason_ = reason;
        return false;
    }

    static constexpr auto max_ = std::numeric_limits<std::uintptr_t>::max();
    inline static std::atomic_flag leased_{};
    gdr_t context_{};
    gdr_mh_t handle_{};
    void* base_{};
    std::uintptr_t gpu_{};
    std::size_t bytes_{};
    bool pinned_{}, copy_failed_{}, close_failed_{};
    const char* reason_ = "not_prepared";
#else
    bool prepare(std::uintptr_t, std::size_t, std::size_t) noexcept { return false; }
    bool available() const noexcept { return false; }
    const char* reason() const noexcept { return "gdrcopy_disabled"; }
    int write(Store, const void*, std::size_t) noexcept { return 0; }
    bool close() noexcept { return true; }
#endif
};

} // namespace axon::detail::pcie
