#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>

namespace axon::memory { class MemoryBudget; }

namespace axon::experimental {

// Opt-in FP32 batch C[i] = A[i] B. Requires AXON_WITH_CUDA.
// All spans are packed, row-major, CPU-accessible host memory. The constructor
// copies B. Use a new pipeline for a different layout.
class CudaGemmPipeline {
public:
    enum class TransferMode { staged, pinned, events, duplex };
private:
    struct State;
    struct Execution;
    struct Queue;
    std::unique_ptr<State> state_;
    std::unique_ptr<Queue> queue_;
    std::mutex owner_;
    std::size_t budget_remaining_{}, pinned_slots_{}, pinned_peak_{}, peak_{}, slots_{}, pin_limit_{};
    void grow(std::size_t count, TransferMode, std::size_t pinned_budget, bool prepare);
    void drain_after_failure() noexcept;
    void run_owned(std::span<const float> input, std::span<float> output, Execution* async);
    Queue& pending(std::uint64_t ticket);
public:
    // Peak AXON device and page-locked payload, including B upload staging
    // and cuBLAS workspace. Excludes caller buffers and opaque driver/library costs.
    [[nodiscard]] static std::size_t required_bytes(std::size_t m, std::size_t k,
                                                   std::size_t n, unsigned slots);
    CudaGemmPipeline(int device, std::size_t m, std::size_t k, std::size_t n,
                     std::span<const float> fixed_b, unsigned slots, std::size_t budget_bytes,
                     std::size_t pinned_budget_bytes = SIZE_MAX);
    // Optional shared host cap in addition to both pipeline payload caps.
    // Each pinned allocation is charged in pages, pageable scratch in bytes.
    CudaGemmPipeline(int device, std::size_t m, std::size_t k, std::size_t n,
                     std::span<const float> fixed_b, unsigned slots, std::size_t budget_bytes,
                     std::size_t pinned_budget_bytes, std::shared_ptr<memory::MemoryBudget> host);
    ~CudaGemmPipeline();
    CudaGemmPipeline(const CudaGemmPipeline&) = delete;
    CudaGemmPipeline& operator=(const CudaGemmPipeline&) = delete;

    // Nonempty disjoint spans of exactly batch*m*k and batch*m*n elements.
    // One or two slots. Concurrent calls are rejected. Wait for run() before
    // reclaiming either span or destroying this object. On a CUDA failure
    // discard the entire batch because a prefix may already have been copied.
    // If stream completion cannot be confirmed, internal storage remains
    // quarantined until process exit. Do not retry or recreate the pipeline
    // in a worker with a failed CUDA context.
    void run(std::span<const float> input, std::span<float> output);

    // Idle only. Replace a contiguous range of B in row-major element units.
    // expected_version starts at 1. Keep values unchanged through return.
    // A failed upload invalidates the plan, even if only a prefix was copied.
    [[nodiscard]] std::uint64_t update_weights(std::uint64_t expected_version,
                                                std::size_t offset,
                                                std::span<const float> values);

    // Reserve the native worker and private batch storage off the execution path.
    // The pin cap includes the fixed host slots and the initial B staging peak.
    // Insufficient optional pin capacity falls back to staged storage. No caller
    // memory is registered. A larger submit can grow into pageable storage.
    // duplex requires two slots and uses distinct upload, compute and download
    // streams. It adds no batch payload. Actual overlap depends on the GPU.
    void reserve_async(std::size_t batch, std::size_t pinned_budget = SIZE_MAX,
                       TransferMode mode = TransferMode::events);
    // Effective mode after reservation, including any pin-budget fallback.
    [[nodiscard]] TransferMode transfer_mode();
    [[nodiscard]] std::string diagnostics();

    // One outstanding batch per pipeline. Snapshot inputs on submission.
    // A persistent native worker drives the same CUDA slots as run(). A
    // grow-only host allocation for the input snapshot and private results
    // is charged in addition to required_bytes(). The result returned by
    // wait() remains valid until release(), including while the next
    // consumer is copying it. release() waits and discards unread results.
    // Do not release from another thread while consuming the result.
    [[nodiscard]] std::uint64_t submit(std::span<const float> input);
    [[nodiscard]] bool done(std::uint64_t ticket);
    [[nodiscard]] std::span<const float> wait(std::uint64_t ticket);
    void release(std::uint64_t ticket);
    // For language bindings publishing a private result after wait().
    void publish(std::uint64_t ticket, std::uint64_t copy_ns, std::uint64_t gil_ns);
    [[nodiscard]] std::size_t async_bytes();
};

} // namespace axon::experimental
