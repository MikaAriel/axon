#include <axon/fabric_vendor.hpp>

#include <stdexcept>
#include <utility>
#include <vector>
#ifdef AXON_FABRIC_UCX
#include <ucp/api/ucp.h>
#endif
#ifdef AXON_FABRIC_NCCL
#include <cuda_runtime_api.h>
#include <nccl.h>
#endif

namespace axon::fabric::vendor {
namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
void check(Admission a) {
    require(a.enabled && a.trusted_peer && a.verified_route, "vendor route not admitted");
}
void check(const Buffer& buffer) {
    require(buffer.data && buffer.data.use_count() && buffer.device >= -1 &&
            buffer.bytes && buffer.bytes <= PTRDIFF_MAX &&
            reinterpret_cast<std::uintptr_t>(buffer.data.get()) <= UINTPTR_MAX - buffer.bytes,
            "invalid vendor buffer");
}
} // namespace

Capabilities capabilities() noexcept {
    Capabilities c;
#ifdef AXON_FABRIC_UCX
    ucp_get_version(&c.ucx_major, &c.ucx_minor, &c.ucx_patch);
    c.ucx = c.ucx_major > 1 || (c.ucx_major == 1 && c.ucx_minor >= 13);
#endif
#ifdef AXON_FABRIC_NCCL
    c.nccl = ncclGetVersion(&c.nccl_version) == ncclSuccess && c.nccl_version >= 2700;
#endif
    return c;
}

struct UcxRegion::State {
#ifdef AXON_FABRIC_UCX
    UcxLane lane;
    Buffer buffer;
    ucp_mem_h memory{};
    void* request{};
    bool receive{}, posted{}, failed{};
    ucp_tag_recv_info_t info{};
    std::uint64_t tag{};

    ucp_context_h context() const { return static_cast<ucp_context_h>(lane.context); }
    ucp_worker_h worker() const { return static_cast<ucp_worker_h>(lane.worker); }

    void complete(ucs_status_t status) {
        if (status != UCS_OK || (receive && (info.length != buffer.bytes || info.sender_tag != tag))) {
            failed = true;
            throw std::runtime_error("UCX transfer failed or length/tag mismatch");
        }
    }
#endif
};

UcxRegion::UcxRegion(Admission a, UcxLane lane, Buffer buffer) {
    check(a);
    check(buffer);
    require(lane.owner && lane.owner.use_count() && lane.context && lane.worker && lane.endpoint,
            "invalid UCX ownership or handles");
    if (!capabilities().ucx) throw std::runtime_error("UCX tag adapter unavailable");
#ifdef AXON_FABRIC_UCX
    auto s = std::make_unique<State>();
    s->lane = std::move(lane);
    s->buffer = std::move(buffer);
    const auto kind = s->buffer.device < 0 ? UCS_MEMORY_TYPE_HOST : UCS_MEMORY_TYPE_CUDA;
    ucp_context_attr_t attr{};
    attr.field_mask = UCP_ATTR_FIELD_MEMORY_TYPES;
    if (ucp_context_query(s->context(), &attr) != UCS_OK ||
        !(attr.memory_types & (std::uint64_t{1} << kind)))
        throw std::runtime_error("UCX memory type unavailable");
    ucp_mem_map_params_t params{};
    params.field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS | UCP_MEM_MAP_PARAM_FIELD_LENGTH;
    params.address = s->buffer.data.get();
    params.length = s->buffer.bytes;
    // Let UCP detect the allocation type instead of forcing a caller hint.
    if (ucp_mem_map(s->context(), &params, &s->memory) != UCS_OK)
        throw std::runtime_error("UCX registration failed");
    ucp_mem_attr_t mapped{};
    mapped.field_mask = UCP_MEM_ATTR_FIELD_MEM_TYPE;
    if (ucp_mem_query(s->memory, &mapped) != UCS_OK || mapped.mem_type != kind) {
        if (ucp_mem_unmap(s->context(), s->memory) != UCS_OK) (void)s.release();
        throw std::runtime_error("UCX registered memory type mismatch");
    }
    state_ = std::move(s);
#endif
}

void UcxRegion::post(Direction direction, std::uint64_t tag) {
    require(direction == Direction::send || direction == Direction::receive, "invalid UCX direction");
#ifdef AXON_FABRIC_UCX
    if (!state_ || state_->failed || state_->request) throw std::logic_error("UCX region not idle");
    auto& s = *state_;
    s.receive = direction == Direction::receive;
    s.info = {};
    s.tag = tag;
    ucp_request_param_t param{};
    param.op_attr_mask = UCP_OP_ATTR_FIELD_MEMH;
    param.memh = s.memory;
    void* p = s.buffer.data.get();
    if (s.receive) {
        param.op_attr_mask |= UCP_OP_ATTR_FIELD_RECV_INFO;
        param.recv_info.tag_info = &s.info;
        s.request = ucp_tag_recv_nbx(s.worker(), p, s.buffer.bytes, tag, UINT64_MAX, &param);
    } else {
        auto ep = static_cast<ucp_ep_h>(s.lane.endpoint);
        s.request = ucp_tag_send_nbx(ep, p, s.buffer.bytes, tag, &param);
    }
    if (UCS_PTR_IS_ERR(s.request)) {
        s.request = nullptr;
        s.failed = true;
        throw std::runtime_error("UCX post failed");
    }
    s.posted = true;
    if (!s.request) s.complete(UCS_OK);
#else
    (void)tag;
    throw std::runtime_error("UCX disabled");
#endif
}

bool UcxRegion::poll() {
#ifdef AXON_FABRIC_UCX
    if (!state_ || !state_->posted || state_->failed) throw std::logic_error("UCX region has no valid post");
    auto& s = *state_;
    if (!s.request) return true;
    ucp_worker_progress(s.worker());
    const auto status = s.receive ? ucp_tag_recv_request_test(s.request, &s.info)
                                  : ucp_request_check_status(s.request);
    if (status == UCS_INPROGRESS) return false;
    ucp_request_free(std::exchange(s.request, nullptr));
    s.complete(status);
    return true;
#else
    throw std::runtime_error("UCX disabled");
#endif
}

void UcxRegion::close() {
#ifdef AXON_FABRIC_UCX
    if (!state_) return;
    if (state_->request) throw std::logic_error("UCX transfer outstanding");
    if (ucp_mem_unmap(state_->context(), state_->memory) != UCS_OK) {
        (void)state_.release();
        throw std::runtime_error("UCX deregistration failed");
    }
    state_.reset();
#endif
}

UcxRegion::~UcxRegion() {
    try { close(); }
    catch (...) { (void)state_.release(); }
}

#ifdef AXON_FABRIC_NCCL
namespace {
void cuda_ok(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void nccl_ok(ncclResult_t code) {
    if (code != ncclSuccess) throw std::runtime_error(ncclGetErrorString(code));
}
struct Restore {
    int device{};
    Restore() { cuda_ok(cudaGetDevice(&device)); }
    ~Restore() { cudaSetDevice(device); }
};

struct Rank {
    NcclRank binding;
    int rank{}, count{};
    cudaEvent_t event{};
    auto comm() const { return static_cast<ncclComm_t>(binding.communicator); }
    auto stream() const { return static_cast<cudaStream_t>(binding.stream); }
    void activate() const { cuda_ok(cudaSetDevice(binding.input.device)); }

    void prepare() {
        activate();
        int device{};
        nccl_ok(ncclCommCuDevice(comm(), &device));
        nccl_ok(ncclCommUserRank(comm(), &rank));
        nccl_ok(ncclCommCount(comm(), &count));
        require(device == binding.input.device && count > 0 && rank >= 0 && rank < count,
                "NCCL rank binding mismatch");
        for (const auto* b : {&binding.input, &binding.output}) {
            cudaPointerAttributes a{};
            cuda_ok(cudaPointerGetAttributes(&a, b->data.get()));
            require(a.type == cudaMemoryTypeDevice && a.device == device, "wrong NCCL allocation");
        }
        cudaStreamCaptureStatus capture{};
        cuda_ok(cudaStreamIsCapturing(stream(), &capture));
        require(capture == cudaStreamCaptureStatusNone, "capturing stream unsupported");
        cuda_ok(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        // Recording an event also checks device affinity of the stream.
        cuda_ok(cudaEventRecord(event, stream()));
    }
    void healthy() const {
        ncclResult_t status{};
        nccl_ok(ncclCommGetAsyncError(comm(), &status));
        nccl_ok(status);
    }
};
} // namespace
#endif

struct NcclBatch::State {
#ifdef AXON_FABRIC_NCCL
    std::vector<Rank> ranks;
    bool done{};
    ~State() {
        for (auto& r : ranks) if (r.event) cudaEventDestroy(r.event);
    }

    void launch(Operation op) {
        nccl_ok(ncclGroupStart());
        try {
            for (auto& r : ranks) {
                r.activate();
                const auto& b = r.binding;
                auto* src = b.input.data.get();
                auto* dst = b.output.data.get();
                if (op == Operation::exchange) {
                    nccl_ok(ncclSend(src, b.input.bytes, ncclUint8, b.peer, r.comm(), r.stream()));
                    nccl_ok(ncclRecv(dst, b.output.bytes, ncclUint8, b.peer, r.comm(), r.stream()));
                } else {
                    const bool fp32 = op == Operation::sum_f32;
                    nccl_ok(ncclAllReduce(src, dst, b.input.bytes / (fp32 ? 4 : 8),
                                          fp32 ? ncclFloat32 : ncclFloat64, ncclSum, r.comm(), r.stream()));
                }
            }
        } catch (...) {
            (void)ncclGroupEnd();
            throw;
        }
        // Only a completed blocking group guarantees all nodes were enqueued.
        nccl_ok(ncclGroupEnd());
        for (auto& r : ranks) {
            r.activate();
            cuda_ok(cudaEventRecord(r.event, r.stream()));
        }
    }
#endif
};

NcclBatch::NcclBatch(Admission a, Operation op, std::span<const NcclRank> ranks) {
    check(a);
    require(op == Operation::exchange || op == Operation::sum_f32 || op == Operation::sum_f64,
            "invalid NCCL operation");
    require(!ranks.empty(), "no NCCL ranks");
    const std::size_t unit = op == Operation::exchange ? 1 : op == Operation::sum_f32 ? 4 : 8;
    for (const auto& r : ranks) {
        check(r.input);
        check(r.output);
        const auto x = reinterpret_cast<std::uintptr_t>(r.input.data.get());
        const auto y = reinterpret_cast<std::uintptr_t>(r.output.data.get());
        require(r.owner && r.owner.use_count() && r.communicator && r.stream &&
                r.input.device >= 0 && r.input.device == r.output.device &&
                r.input.bytes == r.output.bytes && r.input.bytes == ranks[0].input.bytes &&
                r.input.bytes % unit == 0 && !(x % unit) && !(y % unit) &&
                (x + r.input.bytes <= y || y + r.output.bytes <= x),
                "invalid NCCL ownership, device, layout or alias");
    }
    if (!capabilities().nccl) throw std::runtime_error("NCCL adapter unavailable");
#ifdef AXON_FABRIC_NCCL
    Restore restore;
    auto s = std::make_unique<State>();
    for (const auto& b : ranks) s->ranks.push_back({b});
    for (auto& r : s->ranks) {
        r.prepare();
        r.healthy();
        if (op == Operation::exchange)
            require(r.binding.peer >= 0 && r.binding.peer < r.count && r.rank != r.binding.peer,
                    "invalid NCCL peer");
    }
    for (const auto& r : s->ranks) for (const auto& other : s->ranks) {
        if (&other == &r) continue;
        require(other.count == r.count && other.rank != r.rank &&
                other.binding.input.device != r.binding.input.device, "duplicate NCCL rank or device");
        if (op == Operation::exchange && r.binding.peer == other.rank)
            require(other.binding.peer == r.rank, "nonreciprocal NCCL exchange");
    }
    try { s->launch(op); }
    catch (...) { (void)s.release(); throw; }
    state_ = std::move(s);
#endif
}

bool NcclBatch::poll() {
#ifdef AXON_FABRIC_NCCL
    if (!state_) throw std::logic_error("NCCL batch failed");
    if (state_->done) return true;
    try {
        Restore restore;
        bool complete = true;
        for (auto& r : state_->ranks) {
            r.activate();
            r.healthy();
            auto status = cudaEventQuery(r.event);
            if (status == cudaErrorNotReady) complete = false;
            else cuda_ok(status);
        }
        state_->done = complete;
        return complete;
    } catch (...) {
        (void)state_.release();
        throw;
    }
#else
    throw std::runtime_error("NCCL disabled");
#endif
}

NcclBatch::~NcclBatch() {
#ifdef AXON_FABRIC_NCCL
    if (state_ && !state_->done) (void)state_.release();
#endif
}
} // namespace axon::fabric::vendor
