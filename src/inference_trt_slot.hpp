#pragma once

#include <axon/inference_tensorrt.hpp>
#include <axon/inference.hpp>
#include <atomic>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace axon::inference::detail {

struct TrtTensor {
    int rank{};
    std::int64_t rows{}, cols{}, stride{}, inner{};
    bool device{}, fp32{}, linear{}, vectorized{}, shape_io{};
    Shape checked() const {
        if (rank!=2 || rows<=0 || cols<=0 || stride!=cols || inner!=1 ||
            !device || !fp32 || !linear || vectorized || shape_io ||
            std::uint64_t(rows)>std::uint64_t(PTRDIFF_MAX)/4/std::uint64_t(cols))
            throw std::invalid_argument("TensorRT requires static packed rank-2 FP32 device I/O");
        return {std::size_t(rows),std::size_t(cols)};
    }
};

inline void trt_ranges(const ArrayDescriptor& a, const ArrayDescriptor& b, std::size_t alignment) {
    auto address=[&](const ArrayDescriptor& d) {
        const auto p=reinterpret_cast<std::uintptr_t>(d.data);
        if (!p || p%alignment || !d.bytes || p>UINTPTR_MAX-d.bytes)
            throw std::invalid_argument("invalid TensorRT allocation range or alignment");
        return p;
    };
    const auto x=address(a),y=address(b);
    if (x<y+b.bytes && y<x+a.bytes) throw std::invalid_argument("TensorRT I/O overlap");
}

inline void trt_host(const ArrayContext& ctx,const Array& host,const Array& device) {
    auto& h=host.descriptor();
    auto& d=device.descriptor();
    if (!ctx.owns(host) || !host.pinned() || h.device!=-1 || h.precision!=32 ||
        h.complex_data || h.rows!=d.rows || h.columns!=d.columns || h.stride!=h.columns || h.bytes!=d.bytes)
        throw std::invalid_argument("expected matching packed FP32 pinned slot buffer");
}

// Transient state is embedded in the slot. If device completion is unknown,
// retain every lease until a successful drain, including caller-owned buffers.
class TrtSubmission {
    struct Flight {
        ArrayRead source;
        ArrayWrite uploaded, result, downloaded;
        bool started{};
        ~Flight() {
            if (started) return; // unpublished writes are invalidated by RAII
            uploaded.cancel_unwritten();
            result.cancel_unwritten();
            downloaded.cancel_unwritten();
        }
        void acquire(const Array& x, Array& dx, Array& dy, Array* host) {
            int status;
            source=x.try_read(status);
            if (!source) throw NumericError(status,"TensorRT input unavailable");
            auto get=[&](Array& target) {
                auto lease=target.try_write(status);
                if (!lease) throw NumericError(status,"TensorRT output unavailable");
                return lease;
            };
            if (host) {
                uploaded=get(dx);
                downloaded=get(*host);
            }
            result=get(dy);
        }
    };
    std::optional<Flight> flight;
    std::mutex gate;
    std::atomic<bool> poisoned{};
public:
    bool failed() const noexcept { return poisoned.load(); }
    bool uncertain() const noexcept { return flight.has_value(); }
    void drained() noexcept { flight.reset(); }

    // submit and wait must both be noexcept. Even a failed enqueue can
    // have issued work and requires synchronization before releasing leases.
    template<class Submit,class Wait>
    void execute(const Array& source,Array& dx,Array& dy,Array* host,Submit submit,Wait wait) {
        static_assert(noexcept(submit()) && noexcept(wait()));
        std::unique_lock lock(gate,std::try_to_lock);
        if (!lock) throw NumericError(AXON_NUMERIC_BUSY,"TensorRT slot busy");
        if (failed()) throw std::runtime_error("replace failed TensorRT slot");
        auto& request=flight.emplace();
        try { request.acquire(source,dx,dy,host); }
        catch (...) { flight.reset(); throw; }
        request.started=true;
        const bool accepted=submit();
        if (!wait()) {
            poisoned=true;
            throw std::runtime_error("TensorRT completion uncertain, slot quarantined");
        }
        if (!accepted) {
            poisoned=true;
            flight.reset();
            throw std::runtime_error("TensorRT submission failed, discard output");
        }
        request.uploaded.commit();
        request.result.commit();
        request.downloaded.commit();
        flight.reset();
    }
};

} // namespace axon::inference::detail
