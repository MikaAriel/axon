#include <axon/fabric_vendor.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
#include <stdexcept>
#include <string_view>
#include <thread>
#ifdef AXON_FABRIC_UCX
#include <ucp/api/ucp.h>
#endif
#ifdef AXON_FABRIC_NCCL
#include <cuda_runtime_api.h>
#include <nccl.h>
#endif

namespace {
using namespace axon::fabric::vendor;
constexpr Admission admitted{true, true, true};

void check(bool ok) {
    if (!ok) throw std::runtime_error("vendor test failed");
}

template<class Error = std::invalid_argument>
void reject(auto fn) {
    try { fn(); }
    catch (const Error&) { return; }
    throw std::runtime_error("unexpected vendor acceptance");
}

void until(auto ready) {
    using Clock = std::chrono::steady_clock;
    const auto limit = Clock::now() + std::chrono::seconds(10);
    while (!ready()) {
        if (Clock::now() >= limit) throw std::runtime_error("completion not established");
        std::this_thread::yield();
    }
}

void admission() {
    auto p = std::make_shared<double>(1), q = std::make_shared<double>(2);
    UcxLane lane{p, p.get(), p.get(), p.get()};
    Buffer host{p, sizeof(double)};
    std::array<NcclRank, 1> ranks{{{p, p.get(), p.get(), 1, {p, 8, 0}, {q, 8, 0}}}};
    using Op = NcclBatch::Operation;
    for (auto a : {Admission{}, Admission{false, true, true}, Admission{true, false, true},
                   Admission{true, true, false}}) {
        reject([&] { UcxRegion region(a, lane, host); });
        reject([&] { NcclBatch batch(a, Op::exchange, ranks); });
    }
    reject([&] { UcxRegion region(admitted, lane, {p, 0}); });
    reject([&] { UcxRegion region(admitted, {}, host); });
    reject([&] { NcclBatch batch(admitted, Op::sum_f32, {}); });
    ranks[0].output = ranks[0].input;
    reject([&] { NcclBatch batch(admitted, Op::sum_f64, ranks); });
    ranks[0].output = {q, 7, 0};
    reject([&] { NcclBatch batch(admitted, Op::exchange, ranks); });
    ranks[0].output = {q, 8, 0};
    const auto caps = capabilities();
    check(!caps.nccl || caps.nccl_version > 0);
    check(!caps.ucx || caps.ucx_major > 0);
    if (!caps.nccl)
        reject<std::runtime_error>([&] { NcclBatch batch(admitted, Op::sum_f64, ranks); });
    if (!caps.ucx)
        reject<std::runtime_error>([&] { UcxRegion region(admitted, lane, host); });
    std::cout << "admission=passed ucx=" << caps.ucx << " nccl=" << caps.nccl
              << " ucx_version=" << caps.ucx_major << '.' << caps.ucx_minor << '.' << caps.ucx_patch
              << " nccl_version=" << caps.nccl_version << '\n';
}

#ifdef AXON_FABRIC_UCX
struct Self {
    ucp_context_h context{};
    ucp_worker_h worker{};
    ucp_ep_h endpoint{};

    void init() {
        ucp_params_t params{};
        params.field_mask = UCP_PARAM_FIELD_FEATURES;
        params.features = UCP_FEATURE_TAG;
        check(ucp_init(&params, nullptr, &context) == UCS_OK);
        ucp_worker_params_t setup{};
        setup.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
        setup.thread_mode = UCS_THREAD_MODE_SINGLE;
        check(ucp_worker_create(context, &setup, &worker) == UCS_OK);
        ucp_worker_attr_t info{};
        info.field_mask = UCP_WORKER_ATTR_FIELD_ADDRESS;
        check(ucp_worker_query(worker, &info) == UCS_OK);
        ucp_ep_params_t dest{};
        dest.field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS;
        dest.address = info.address;
        auto rc = ucp_ep_create(worker, &dest, &endpoint);
        ucp_worker_release_address(worker, info.address);
        check(rc == UCS_OK);
    }

    void close() {
        ucp_request_param_t params{};
        auto p = ucp_ep_close_nbx(endpoint, &params);
        check(!UCS_PTR_IS_ERR(p));
        if (p) {
            until([&] {
                ucp_worker_progress(worker);
                return ucp_request_check_status(p) != UCS_INPROGRESS;
            });
            check(ucp_request_check_status(p) == UCS_OK);
            ucp_request_free(p);
        }
        ucp_worker_destroy(worker);
        ucp_cleanup(context);
    }
};

void self_exchange() {
    auto self = std::make_shared<Self>();
    self->init();
    UcxLane lane{self, self->context, self->worker, self->endpoint};
    using Data = std::array<unsigned char, 4096>;
    auto src = std::make_shared<Data>(), dst = std::make_shared<Data>();
    UcxRegion from(admitted, lane, {{src, src->data()}, src->size()});
    UcxRegion to(admitted, lane, {{dst, dst->data()}, dst->size()});
    using D = UcxRegion::Direction;
    reject<std::logic_error>([&] { (void)to.poll(); });
    for (unsigned i = 1; i <= 3; ++i) {
        src->fill(13 * i);
        dst->fill(0);
        to.post(D::receive, i);
        reject<std::logic_error>([&] { to.close(); });
        reject<std::logic_error>([&] { to.post(D::receive, i); });
        from.post(D::send, i);
        until([&] { return from.poll() && to.poll(); });
        check(*src == *dst);
    }
    from.close();
    to.close();
    self->close();
    std::cout << "ucx_self=passed bytes=4096 transfers=3\n";
}
#endif

#ifdef AXON_FABRIC_NCCL
struct Pair {
    ncclComm_t comm[2]{};
    cudaStream_t stream[2]{};
    void* input[2]{};
    void* output[2]{};
    ~Pair() {
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(d);
            if (comm[d]) ncclCommDestroy(comm[d]);
            if (input[d]) cudaFree(input[d]);
            if (output[d]) cudaFree(output[d]);
            if (stream[d]) cudaStreamDestroy(stream[d]);
        }
    }
};

void two_devices() {
    int count{};
    check(cudaGetDeviceCount(&count) == cudaSuccess && count >= 2);
    auto pair = std::make_shared<Pair>();
    const int devices[]{0, 1};
    check(ncclCommInitAll(pair->comm, 2, devices) == ncclSuccess);
    using Data = std::array<float, 1024>;
    std::array<Data, 2> host{};
    std::array<NcclRank, 2> ranks;
    for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d) == cudaSuccess);
        check(cudaStreamCreateWithFlags(&pair->stream[d], cudaStreamNonBlocking) == cudaSuccess);
        check(cudaMalloc(&pair->input[d], sizeof(Data)) == cudaSuccess);
        check(cudaMalloc(&pair->output[d], sizeof(Data)) == cudaSuccess);
        for (unsigned j = 0; j < host[d].size(); ++j) host[d][j] = float(j + 7 * d);
        check(cudaMemcpyAsync(pair->input[d], host[d].data(), sizeof(Data),
                              cudaMemcpyHostToDevice, pair->stream[d]) == cudaSuccess);
        ranks[d] = {pair, pair->comm[d], pair->stream[d], 1 - d,
                    {{pair, pair->input[d]}, sizeof(Data), d},
                    {{pair, pair->output[d]}, sizeof(Data), d}};
    }
    using Op = NcclBatch::Operation;
    for (auto op : {Op::exchange, Op::sum_f32}) {
        NcclBatch batch(admitted, op, ranks);
        until([&] { return batch.poll(); });
        check(batch.poll());
        for (int d = 0; d < 2; ++d) {
            Data result{};
            check(cudaSetDevice(d) == cudaSuccess);
            check(cudaMemcpy(result.data(), pair->output[d], sizeof(Data),
                             cudaMemcpyDeviceToHost) == cudaSuccess);
            for (unsigned j = 0; j < result.size(); ++j)
                check(result[j] == (op == Op::exchange ? host[1 - d][j] : host[0][j] + host[1][j]));
        }
    }
    std::cout << "nccl_exchange=passed nccl_sum_f32=passed ranks=2 bytes_per_rank=4096\n";
}
#include "fabric_vendor_bench.inc"
#endif
} // namespace

int main(int argc, char** argv) try {
    // Test-process-only controls precede all vendor SDK calls. Production
    // adapters inherit the caller's externally verified fabric configuration.
#ifdef AXON_FABRIC_NCCL
    const bool benchmark = argc == 3 && std::string_view(argv[1]) == "--nccl-bench";
    if (benchmark || (argc == 2 && std::string_view(argv[1]) == "--nccl")) {
        check(setenv("NCCL_SOCKET_IFNAME", "=lo", 1) == 0);
        check(setenv("NCCL_IB_DISABLE", "1", 1) == 0);
        check(setenv("NCCL_NET", "Socket", 1) == 0);
    }
    if (benchmark) {
        const std::string_view value = argv[2];
        check(value.size() == 1 && value.front() >= '1' && value.front() <= '3');
        bench(unsigned(value.front() - '0'));
        return 0;
    }
#endif
#ifdef AXON_FABRIC_UCX
    if (argc == 2 && std::string_view(argv[1]) == "--ucx")
        check(setenv("UCX_TLS", "self,sm", 1) == 0);
#endif
    admission();
    if (argc == 1) return 0;
#ifdef AXON_FABRIC_UCX
    if (argc == 2 && std::string_view(argv[1]) == "--ucx") {
        self_exchange();
        return 0;
    }
#endif
#ifdef AXON_FABRIC_NCCL
    if (argc == 2 && std::string_view(argv[1]) == "--nccl") {
        two_devices();
        return 0;
    }
#endif
    (void)argv;
    throw std::invalid_argument("unknown or disabled fabric test");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
