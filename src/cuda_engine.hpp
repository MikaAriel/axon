#pragma once
#include <axon/numeric.hpp>
#include "cuda_row_layout.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace axon::detail {
struct CudaConfig {
    int device = 0;
    unsigned latency_sms = 0;
    std::size_t chunk_bytes = 0;
    int latency_polls = -1, bulk_polls = -1; // -1 inherits the build setting.
    unsigned chunks_per_wait = 1;
    bool mapped_io = false;
    unsigned optimization_flags = 0;
};
enum class Transfer { h2d, d2h, d2d };

struct CudaKernel {
    virtual ~CudaKernel() = default;
    virtual bool uses_blas_lt() const noexcept { return false; }
    virtual std::string optimization() const { return "{}"; }
    virtual std::size_t workspace_bytes() const = 0;
    virtual void execute(const void* a, const void* b, void* out, void* workspace,
                         unsigned mapped_mask = 0) = 0;
};

// Per-buffer DMA completion. Never shared between independent plans.
struct TransferEvent {
    virtual ~TransferEvent() = default;
    virtual void record(bool bulk) = 0;
    virtual void wait(bool bulk) = 0;
};

struct CudaReplay {
    virtual ~CudaReplay() = default;
    virtual void launch() = 0;
};

inline constexpr std::size_t operator_workspace_bytes = 4*1024*1024;
struct CudaEngine {
    virtual void residual_norm64(const void*,const void*,const void*,const void*,void*,int,double) {
        throw NumericError(AXON_NUMERIC_UNAVAILABLE, "CUDA residual norm unavailable");
    }
    virtual void apply(unsigned, const void*, const void*, const void*, void*, unsigned,
                       int,int,int,int,double,double,void*,unsigned,int,int,int) {
        throw NumericError(AXON_NUMERIC_UNAVAILABLE, "operators disabled");
    }
    virtual ~CudaEngine() = default;
    // Device allocations must be zero-filled before returning, including on reuse.
    virtual std::shared_ptr<void> allocate(std::size_t bytes, bool pinned) = 0;
    virtual std::unique_ptr<CudaKernel> prepare(const NumericOptions&, bool bulk, unsigned flags = ~0u) = 0;
    // Optional fixed-binding linear epilogue. Unsupported descriptors
    // return an empty kernel before anything is submitted.
    virtual std::unique_ptr<CudaKernel> prepare_linear(const NumericOptions&, const void*, bool) { return {}; }
    virtual void copy(void* dst, const void* src, std::size_t bytes, Transfer kind, bool bulk) = 0;
    virtual void synchronize(bool bulk) = 0;
    virtual std::unique_ptr<TransferEvent> transfer_event() {
        throw NumericError(AXON_NUMERIC_UNAVAILABLE, "CUDA transfer events unavailable");
    }
    virtual void finish_exchange(bool bulk) { synchronize(bulk); }
    virtual std::uintptr_t stream(bool bulk) const = 0;
    virtual std::string diagnostics() const = 0;
    virtual const std::string& uuid_bytes() const noexcept = 0;
    virtual bool owns(const void* p, std::size_t bytes) const = 0;
    virtual bool mapped_io() const noexcept = 0;
    // Capture only submits to a recording stream. A null result means no
    // execution took place and the caller can safely use ordinary submission.
    virtual std::unique_ptr<CudaReplay> capture(bool bulk, void (*enqueue)(void*), void*) = 0;
    // A failed drain also needs to cover errors entering a CUDA context.
    // Production engines retain all outstanding allocations in this state.
    virtual void quarantine() noexcept {}
};
std::shared_ptr<CudaEngine> make_cuda_engine(const CudaConfig&);
} // namespace axon::detail
