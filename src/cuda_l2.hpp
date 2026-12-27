#pragma once

#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace axon::detail {

// Stream-local hints only. The primary context may have other owners. Never
// set its cache limit or reset the context's persisting lines here.
class CudaL2 {
    std::size_t capacity_{}, maximum_{}, limit_{};
    std::atomic<std::size_t> windows_{}, skipped_{}, last_bytes_{};
    bool supported_{};

    static void checked(CUresult status, const char* operation) {
        if (status == CUDA_SUCCESS) return;
        const char* error{};
        cuGetErrorName(status, &error);
        throw std::runtime_error(std::string(operation) + ": " + (error ? error : std::to_string(status)));
    }

    struct Restore {
        CUstream stream;
        CUstreamAttrValue previous{};
        std::atomic<bool>& poisoned;
        bool active{};

        CUresult reset() noexcept {
            if (!active) return CUDA_SUCCESS;
            active = false;
            const auto rc = cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &previous);
            if (rc != CUDA_SUCCESS) poisoned.store(true);
            return rc;
        }
        ~Restore() { reset(); }
    };

public:
    // Called once with the owning context current. The limit is a snapshot,
    // not a reservation. With no set-aside a window alone is still a hint.
    void init(CUdevice device, bool green) {
        if (green) return;
        int major{}, cap{}, max{};
        checked(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
                "query L2 capability");
        if (major < 8) return;
        checked(cuDeviceGetAttribute(&cap, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, device),
                "query L2 capacity");
        checked(cuDeviceGetAttribute(&max, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, device),
                "query L2 window");
        if (cap <= 0 || max <= 0) return;
        const auto rc = cuCtxGetLimit(&limit_, CU_LIMIT_PERSISTING_L2_CACHE_SIZE);
        if (rc == CUDA_ERROR_UNSUPPORTED_LIMIT || rc == CUDA_ERROR_NOT_SUPPORTED) return;
        checked(rc, "query L2 limit");
        capacity_ = std::size_t(cap);
        maximum_ = std::size_t(max);
        supported_ = true;
    }

    // The caller serializes submissions on this stream. Apply the policy to
    // the actual operands, never to an earlier preparation or capture address.
    template<class F>
    void submit(CUstream stream, bool recording, unsigned mapped_mask, bool gemv,
                const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes,
                std::atomic<bool>& poisoned, F&& launch) {
        const auto bytes = gemv ? a_bytes : b_bytes;
        if (!supported_ || recording || (mapped_mask & (gemv ? 1u : 2u)) ||
            bytes < 64 * 1024 || bytes > maximum_) {
            skipped_.fetch_add(1, std::memory_order_relaxed);
            launch();
            return;
        }
        CUstreamAttrValue value{};
        auto& w = value.accessPolicyWindow;
        w.base_ptr = const_cast<void*>(gemv ? a : b);
        w.num_bytes = bytes;
        const auto target = limit_ ? std::min(limit_, capacity_) : capacity_;
        w.hitRatio = std::min(1.f, float(target) / float(bytes));
        w.hitProp = CU_ACCESS_PROPERTY_PERSISTING;
        w.missProp = CU_ACCESS_PROPERTY_NORMAL;

        Restore restore{stream, {}, poisoned};
        checked(cuStreamGetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &restore.previous),
                "read L2 policy");
        checked(cuStreamSetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &value),
                "apply L2 policy");
        restore.active = true;
        launch();
        checked(restore.reset(), "restore L2 policy");
        last_bytes_.store(bytes, std::memory_order_relaxed);
        windows_.fetch_add(1, std::memory_order_relaxed);
    }

    std::string diagnostics() const {
        return std::string(",\"l2_supported\":") + (supported_ ? "true" : "false") +
            ",\"l2_limit_bytes\":" + std::to_string(limit_) +
            ",\"l2_capacity_bytes\":" + std::to_string(capacity_) +
            ",\"l2_max_window_bytes\":" + std::to_string(maximum_) +
            ",\"l2_windows\":" + std::to_string(windows_.load(std::memory_order_relaxed)) +
            ",\"l2_skipped\":" + std::to_string(skipped_.load(std::memory_order_relaxed)) +
            ",\"l2_last_bytes\":" + std::to_string(last_bytes_.load(std::memory_order_relaxed));
    }
};

} // namespace axon::detail
