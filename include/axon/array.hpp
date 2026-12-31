#pragma once
#include "array.h"
#include "runtime.hpp"
#include <span>
#include <vector>

namespace axon {
namespace detail { struct ArrayRegion; struct ArrayState; struct ArrayStorage; struct ArrayOperation; struct ArrayBatch; struct OperatorExchange; struct Comparison; }
enum class ArrayGraphMode { staged, chained, replay };

// Optional CUDA candidates. A measured plan may override the defaults for
// one exact binding without modifying its context or concurrent plans.
namespace cuda_options {
inline constexpr unsigned parallel_pool = 1, tiled_transpose = 2, blas_lt = 4, l2_window = 8;
inline constexpr unsigned fused_pool_64 = 16, fused_pool_128 = 32, fused_pool_256 = 64, fuse_add_norm = 128;
// The optional Lt epilogue can change rounding relative to separate addition.
inline constexpr unsigned fold_transpose = 256, fuse_linear_bias = 512;
// One thread per packed FP32 element for supported pointwise operators.
inline constexpr unsigned compact_pointwise = 1024;
// One warp per short FP32 row for sum, softmax and layer norm.
inline constexpr unsigned warp_rows = 2048;
// Keep nonterminal packed reshapes as read-only views of their input.
inline constexpr unsigned packed_views = 4096;
// Opt in to scaled FP32 moments for short warp layer norm only.
inline constexpr unsigned fp32_moments = 8192;
// Manual FP32 candidate: 8-lane reductions, tiled replication/broadcast,
// single-use repeat + broadcast and bias + SiLU. Inspect plan diagnostics;
// unsupported nodes keep their ordinary kernels. Never selected by default.
inline constexpr unsigned specialized_rows = 16384;
// Packed FP32 single-use bias + ReLU and residual + 64-column affine layer norm.
// Combine with fuse_linear_bias for a required Lt ReLU+bias epilogue on
// matching static linear triples. An unavailable algorithm fails preparation.
inline constexpr unsigned fuse_mlp = 32768;
}
struct ArrayOptions {
    static constexpr int automatic = -2, cpu = -1;
    int device = automatic;                 // nonnegative values select a CUDA ordinal
    bool copy_never = false;
    unsigned latency_sms = 0;
    std::size_t pinned_bytes = SIZE_MAX, device_bytes = SIZE_MAX, chunk_bytes = 0;
    int latency_polls = -1, bulk_polls = -1;  // -1 inherits AXON_CUDA_EVENT_POLLS
    unsigned chunks_per_wait = 1;
    bool mapped_io = false; // opt in to mapped AXON pinned buffers on integrated CUDA
    ArrayGraphMode graph_mode = ArrayGraphMode::staged;
    unsigned optimization_flags = 0;
};
using ArrayDescriptor = axon_array_desc;

// Move-only read lease. Also holds device-only input generations during a graph.
class ArrayRead {
    friend class Array;
    std::shared_ptr<detail::ArrayStorage> storage_;
    std::span<const std::byte> bytes_;
    ArrayRead(const std::shared_ptr<detail::ArrayStorage>&, const ArrayDescriptor&, int&);
public:
    ArrayRead() = default;
    ArrayRead(ArrayRead&&) noexcept = default;
    ArrayRead& operator=(ArrayRead&&) noexcept;
    ~ArrayRead();
    explicit operator bool() const noexcept { return bool(storage_); }
    std::span<const std::byte> bytes() const & noexcept { return storage_ ? bytes_ : std::span<const std::byte>{}; }
    std::span<const std::byte> bytes() const && = delete;
};

// Exclusive lease for a complete external overwrite. The caller must finish
// all accesses (including device synchronization on error) before releasing
// the lease. Dropping an uncommitted lease invalidates the whole allocation.
class ArrayWrite {
    friend class Array;
    std::shared_ptr<detail::ArrayStorage> storage_;
    void* data_{};
    ArrayWrite(const std::shared_ptr<detail::ArrayStorage>&, const ArrayDescriptor&, int&) noexcept;
    void finish(bool success) noexcept;
public:
    ArrayWrite() = default;
    ArrayWrite(ArrayWrite&&) noexcept = default;
    ArrayWrite& operator=(ArrayWrite&&) noexcept;
    ~ArrayWrite();
    explicit operator bool() const noexcept { return bool(storage_); }
    // Same address, device and layout as the leased array. Valid only while held.
    [[nodiscard]] void* data() const & noexcept { return storage_ ? data_ : nullptr; }
    void* data() const && = delete;
    // Publish one generation and release immediately. No effect on empty leases.
    void commit() noexcept { finish(true); }
    // Roll back acquisition only when no store or device work has begun.
    void cancel_unwritten() noexcept;
};

// One logical value, possibly a row slice of a larger shared allocation.
// The optional allocation owner outlives every slice. Raw views are synchronous.
class Array {
    friend struct detail::ArrayRegion;
    friend class ArrayContext;
    friend class OperatorChain;
    friend struct detail::ArrayOperation;
    friend struct detail::ArrayBatch;
    std::shared_ptr<detail::ArrayStorage> storage_;
    ArrayDescriptor desc_{};
    Array(std::shared_ptr<detail::ArrayStorage>, ArrayDescriptor);
public:
    Array() = default;
    explicit operator bool() const noexcept { return bool(storage_); }
    [[nodiscard]] const ArrayDescriptor& descriptor() const noexcept { return desc_; }
    [[nodiscard]] std::uint64_t generation() const noexcept;
    [[nodiscard]] bool pinned() const noexcept;
    [[nodiscard]] bool immutable() const noexcept;
    // Raw snapshot only. Keep the array alive and provide external synchronization.
    // Use try_read() to retain the allocation and exclude AXON writers.
    [[nodiscard]] std::span<const std::byte> try_host_view() const & noexcept;
    [[nodiscard]] ArrayRead try_read() const;
    // Only AXON_NUMERIC_BUSY allows a retry without replacing invalid input.
    [[nodiscard]] ArrayRead try_read(int& status) const;
    // Excludes AXON readers and writers sharing this storage, including slices.
    // Requires a writable full extent. A complete overwrite can repair invalid data.
    [[nodiscard]] ArrayWrite try_write(int& status) noexcept;
    std::span<const std::byte> try_host_view() const && = delete;
    [[nodiscard]] Array rows(std::size_t first, std::size_t count) const;
};

class ArrayPlan {
    friend class ArrayContext;
    friend struct detail::ArrayBatch;
    std::shared_ptr<detail::ArrayOperation> op_;
    explicit ArrayPlan(std::shared_ptr<detail::ArrayOperation>);
public:
    // Empty b for transforms. Busy is returned before writes, never retried.
    [[nodiscard]] int try_execute(const Array& a, const Array& b, Array& out) const;
    void validate(const Array& a,const Array& b,const Array& out) const;
    void execute(const Array& a, const Array& b, Array& out) const;
    [[nodiscard]] int device() const;
    // True only when all prepared execution slots actually selected cuBLASLt.
    [[nodiscard]] bool uses_blas_lt() const noexcept;
    [[nodiscard]] bool calibration_reused() const noexcept;
    [[nodiscard]] const char* provider_name() const noexcept;
    [[nodiscard]] const char* kernel_name() const noexcept;
    [[nodiscard]] std::string diagnostics() const;
};

using OperatorNode = axon_operator_node;

// Prepared CUDA operators with fixed input and output addresses. Copies
// share one execution slot. A new plan owns its own private intermediates.
class OperatorChain {
    friend class ArrayContext;
    friend struct detail::OperatorExchange;
    struct Storage;
    std::shared_ptr<Storage> storage_;
    explicit OperatorChain(std::shared_ptr<Storage> storage) : storage_(std::move(storage)) {}
public:
    void execute() const;
    // After an initial execute(), require a captured graph. Never enqueue
    // the ordinary chain as a substitute if capture fails.
    void execute_replay() const;
    // Copy a published pinned input into the first device binding, execute,
    // then copy the result into a disjoint pinned output. Both arrays must
    // belong to the same context. All exchange operands must be full AXON
    // allocations. Publish every consumed input with one complete write
    // (a write to an individual row does not qualify a later exchange).
    // Only the compute nodes can be captured.
    // Set require_replay after warming to reject an unavailable graph.
    void run_pinned(const Array& input, Array& output, bool require_replay=false) const;
    // For model pipelines, transfer only the outer endpoints. The other
    // endpoint is the original device binding, shared with the adjacent plan.
    void run_from_pinned(const Array& input, bool require_replay=false) const;
    void run_to_pinned(Array& output, bool require_replay=false) const;
    // Device buffers for temporary values after reuse. Excludes library workspace.
    [[nodiscard]] std::size_t intermediate_bytes() const noexcept;
    [[nodiscard]] std::size_t fused_biases() const noexcept;
    [[nodiscard]] std::size_t fused_mlp() const noexcept;
    [[nodiscard]] std::string diagnostics() const;
};

class ArrayContext {
    friend struct detail::ArrayBatch;
    friend class OperatorChain;
    std::shared_ptr<detail::ArrayState> state_;
    enum class ComparisonRequest { force, missing, refresh };
    detail::Comparison compare_devices(NumericOptions, const Array&, const Array&, const Array&,
                         bool bulk, int ordinal, unsigned rounds, ComparisonRequest,
                         const TuningCosts* = nullptr) const;
public:
    explicit ArrayContext(const Runtime&, ArrayOptions = {});
    [[nodiscard]] bool owns(const Array&) const noexcept;
    [[nodiscard]] int preferred_device() const noexcept;
    [[nodiscard]] ArrayGraphMode graph_mode() const noexcept;
    [[nodiscard]] std::shared_ptr<memory::MemoryBudget> managed_budget() const;
    [[nodiscard]] Array borrow(ArrayDescriptor, std::shared_ptr<void> owner = {}) const;
    [[nodiscard]] Array empty(ArrayDescriptor, bool pinned = false) const;
    // Packed host arrays default to an N x 1 column vector. Keep borrowed
    // storage alive at a stable address through the last use of every slice.
    template<math::RealBuffer R>
    [[nodiscard]] Array borrow_host(R&& data, std::size_t columns = 1) const {
        using T = std::ranges::range_value_t<R>;
        using Element = std::remove_reference_t<std::ranges::range_reference_t<R>>;
        const auto view = math::matrix(data, columns);
        // The ABI carries constness separately in its writable bit.
        return borrow({const_cast<T*>(view.data.data()), view.data.size_bytes(), view.rows,
                       columns, columns, 8 * sizeof(T), 0, ArrayOptions::cpu, !std::is_const_v<Element>});
    }
    template<math::Real T>
    [[nodiscard]] Array empty_host(std::size_t rows, std::size_t columns = 1, bool pinned = false) const {
        return empty({nullptr, 0, rows, columns, columns, 8 * sizeof(T), 0, ArrayOptions::cpu, 1}, pinned);
    }
    [[nodiscard]] Array device_zeros(ArrayDescriptor) const;
    [[nodiscard]] Array constant(const Array&) const;
    void copy(const Array& from, Array& to) const;
    void cuda_operator(unsigned op, const Array& a, const Array& b, const Array& c,
                       Array& out, unsigned batches=1, double epsilon=1e-5, double scale=1) const;
    [[nodiscard]] OperatorChain prepare_operators(std::span<const OperatorNode> nodes,
        std::span<const Array> inputs, Array& out, bool replay=false) const;
    [[nodiscard]] OperatorChain prepare_operators(std::span<const OperatorNode> nodes,
        std::span<const Array> inputs, Array& out, bool replay, unsigned flags) const;
    [[nodiscard]] ArrayPlan prepare_matmul(const Array&, const Array&, const Array&, unsigned flags) const;
    void to_host(const Array& from, Array& to) const;
    [[nodiscard]] ArrayPlan prepare(NumericOptions, const Array& a, const Array& b,
                                    const Array& out, bool bulk = false) const;
    // Opt in to CPU/CUDA comparison for this host layout, including constant
    // snapshots. Search and validation each use one first call plus 'rounds'
    // paired calls on synthetic data, timed through an FP64 host output sum.
    // A new device needs both windows to agree. This is a placement estimate,
    // not a deadline test. Only preparation may refresh the comparison. Existing
    // plans never switch devices. Explicit devices, resident data and RT are excluded.
    void tune(NumericOptions, const Array& a, const Array& b, const Array& out,
              bool bulk = false, int ordinal = 0, unsigned rounds = 7) const;
    // Compare on first use of this layout. Reuse the result until the
    // existing feedback policy calls for a refresh during preparation.
    [[nodiscard]] ArrayPlan prepare_tuned(NumericOptions, const Array& a, const Array& b,
                                          const Array& out, bool bulk = false) const;
    [[nodiscard]] ArrayPlan prepare_tuned(NumericOptions, const Array& a, const Array& b,
                                          const Array& out, bool bulk, int ordinal, unsigned rounds,
                                          bool force = false) const;
    // Uses RuntimeOptions::expected_calls. Missing transfer costs skip a new comparison.
    [[nodiscard]] ArrayPlan prepare_tuned(NumericOptions, const Array& a, const Array& b,
                                          const Array& out, const TuningCosts&, bool bulk = false,
                                          int ordinal = 0, unsigned rounds = 7) const;
    [[nodiscard]] ArrayPlan prepare_gemv(const Array&, const Array&, const Array&) const;
    [[nodiscard]] ArrayPlan prepare_matmul(const Array&, const Array&, const Array&) const;
    [[nodiscard]] Array matmul(const Array&, const Array&) const;
    [[nodiscard]] Array gemv(const Array&, const Array&) const;
    [[nodiscard]] Array transform(std::uint32_t op, const Array&, std::size_t n) const;
    [[nodiscard]] std::uintptr_t stream(int device, bool bulk = false) const;
    [[nodiscard]] std::string diagnostics() const;
};
} // namespace axon
