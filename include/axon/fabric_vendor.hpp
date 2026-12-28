#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace axon::fabric::vendor {

// SDK availability only. No device, remote endpoint or path is probed.
struct Capabilities {
    bool ucx{}, nccl{};
    unsigned ucx_major{}, ucx_minor{}, ucx_patch{};
    int nccl_version{};
};
[[nodiscard]] Capabilities capabilities() noexcept;

// The caller must authenticate the peer and validate this route separately.
// Nothing starts on discovery. All three decisions default to false.
struct Admission {
    bool enabled{}, trusted_peer{}, verified_route{};
};

// An owning or aliasing shared_ptr to a contiguous, stable allocation.
// Device -1 denotes DRAM. Nonnegative ordinals denote CUDA device memory.
// Grant the adapter exclusive access through completion. Never reset the
// underlying SDK objects or resize/free the buffers while a lease exists.
struct Buffer {
    std::shared_ptr<void> data;
    std::size_t bytes{};
    int device{-1};
};

// Borrow the caller's UCP objects. owner retains context, worker and endpoint.
// Serialize all use of the worker, including progress, on its owning thread.
struct UcxLane {
    std::shared_ptr<void> owner;
    void *context{}, *worker{}, *endpoint{};
};

class UcxRegion {
    struct State;
    std::unique_ptr<State> state_;
public:
    UcxRegion(Admission, UcxLane, Buffer);
    ~UcxRegion();
    UcxRegion(const UcxRegion&) = delete;
    UcxRegion& operator=(const UcxRegion&) = delete;
    enum class Direction { send, receive };
    // One whole-region transfer per post. Use unique peer-specific tags
    // on a trusted worker. Completion of a send is local completion only.
    void post(Direction, std::uint64_t tag);
    [[nodiscard]] bool poll();
    void close(); // refuses outstanding transfers
};

// Caller-owned ready communicator and explicit CUDA stream. owner retains
// both. The caller coordinates matching operations on other ranks.
struct NcclRank {
    std::shared_ptr<void> owner;
    void *communicator{}, *stream{};
    int peer{-1}; // ignored for all-reduce
    Buffer input, output;
};

class NcclBatch {
    struct State;
    std::unique_ptr<State> state_;
public:
    enum class Operation { exchange, sum_f32, sum_f64 };
    // One grouped send+receive or out-of-place all-reduce per local rank,
    // all in one communicator world. Never nest in another NCCL group.
    NcclBatch(Admission, Operation, std::span<const NcclRank> ranks);
    ~NcclBatch();
    NcclBatch(const NcclBatch&) = delete;
    NcclBatch& operator=(const NcclBatch&) = delete;
    [[nodiscard]] bool poll();
};

// Both adapters are single-owner. Poll to completion before destruction.
// If completion cannot be established, the in-flight resources are retained
// until process exit. No resubmit or fallback after submission.
} // namespace axon::fabric::vendor
