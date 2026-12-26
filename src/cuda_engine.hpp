#pragma once
#include <axon/numeric.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace axon::detail {
struct CudaConfig {
    int device = 0;
    unsigned latency_sms = 0;
    std::size_t chunk_bytes = 0;
};
enum class Transfer { h2d, d2h, d2d };

struct CudaKernel {
    virtual ~CudaKernel() = default;
    virtual std::size_t workspace_bytes() const = 0;
    virtual void execute(const void* a, const void* b, void* out, void* workspace) = 0;
};

struct CudaEngine {
    virtual ~CudaEngine() = default;
    virtual std::shared_ptr<void> allocate(std::size_t bytes, bool pinned) = 0;
    virtual std::unique_ptr<CudaKernel> prepare(const NumericOptions&, bool bulk) = 0;
    virtual void copy(void* dst, const void* src, std::size_t bytes, Transfer kind, bool bulk) = 0;
    virtual void synchronize(bool bulk) = 0;
    virtual std::uintptr_t stream(bool bulk) const = 0;
    virtual std::string diagnostics() const = 0;
    virtual bool owns(const void* p, std::size_t bytes) const = 0;
};
std::shared_ptr<CudaEngine> make_cuda_engine(const CudaConfig&);
} // namespace axon::detail
