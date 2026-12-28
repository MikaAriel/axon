// Included only in the explicit NCCL test executable.
using Clock = std::chrono::steady_clock;
using Ns = std::uint64_t;
Ns elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct Staging {
    void* host[2]{};
    cudaEvent_t ready[2]{}, done[2]{};

    void prepare(std::size_t bytes) {
        for (int d = 0; d < 2; ++d) {
            check(cudaSetDevice(d) == cudaSuccess);
            check(cudaHostAlloc(&host[d], bytes, cudaHostAllocPortable) == cudaSuccess);
            check(cudaEventCreateWithFlags(&ready[d], cudaEventDisableTiming) == cudaSuccess);
            check(cudaEventCreateWithFlags(&done[d], cudaEventDisableTiming) == cudaSuccess);
        }
    }

    void exchange(const Pair& pair, std::size_t bytes) {
        // Post both downloads first. Each upload waits for the other
        // device's download via an inter-device event, without a host fence.
        for (int d = 0; d < 2; ++d) {
            check(cudaSetDevice(d) == cudaSuccess);
            check(cudaMemcpyAsync(host[d], pair.input[d], bytes, cudaMemcpyDeviceToHost,
                                  pair.stream[d]) == cudaSuccess);
            check(cudaEventRecord(ready[d], pair.stream[d]) == cudaSuccess);
        }
        for (int d = 0; d < 2; ++d) {
            check(cudaSetDevice(d) == cudaSuccess);
            check(cudaStreamWaitEvent(pair.stream[d], ready[1 - d], 0) == cudaSuccess);
            check(cudaMemcpyAsync(pair.output[d], host[1 - d], bytes, cudaMemcpyHostToDevice,
                                  pair.stream[d]) == cudaSuccess);
            check(cudaEventRecord(done[d], pair.stream[d]) == cudaSuccess);
        }
        until([&] {
            bool complete = true;
            for (int d = 0; d < 2; ++d) {
                check(cudaSetDevice(d) == cudaSuccess);
                const auto rc = cudaEventQuery(done[d]);
                if (rc == cudaErrorNotReady) complete = false;
                else check(rc == cudaSuccess);
            }
            return complete;
        });
    }
    ~Staging() {
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(d);
            if (ready[d]) cudaEventDestroy(ready[d]);
            if (done[d]) cudaEventDestroy(done[d]);
            if (host[d]) cudaFreeHost(host[d]);
        }
    }
};

void bench(unsigned session) {
    constexpr unsigned warmup = 4, samples = 48;
    const auto init = Clock::now();
    int count{}, runtime{}, driver{}, nccl{}, p01{}, p10{};
    check(cudaGetDeviceCount(&count) == cudaSuccess && count >= 2);
    check(cudaRuntimeGetVersion(&runtime) == cudaSuccess);
    check(cudaDriverGetVersion(&driver) == cudaSuccess);
    check(ncclGetVersion(&nccl) == ncclSuccess);
    check(cudaDeviceCanAccessPeer(&p01, 0, 1) == cudaSuccess);
    check(cudaDeviceCanAccessPeer(&p10, 1, 0) == cudaSuccess);
    const auto init_ns = elapsed(init);
    const unsigned seed = 0x41A0369u + session * 1237;
    std::mt19937 rng(seed);
    std::array sizes{4096u, 256u << 10, 4u << 20};
    std::shuffle(sizes.begin(), sizes.end(), rng);
    for (unsigned bytes : sizes) {
        auto start = Clock::now();
        auto pair = std::make_shared<Pair>();
        std::array<NcclRank, 2> ranks;
        for (int d = 0; d < 2; ++d) {
            check(cudaSetDevice(d) == cudaSuccess);
            check(cudaStreamCreateWithFlags(&pair->stream[d], cudaStreamNonBlocking) == cudaSuccess);
            check(cudaMalloc(&pair->input[d], bytes) == cudaSuccess);
            check(cudaMalloc(&pair->output[d], bytes) == cudaSuccess);
        }
        const auto common = elapsed(start);
        start = Clock::now();
        const int devices[]{0, 1};
        check(ncclCommInitAll(pair->comm, 2, devices) == ncclSuccess);
        for (int d = 0; d < 2; ++d)
            ranks[d] = {pair, pair->comm[d], pair->stream[d], 1 - d,
                        {{pair, pair->input[d]}, bytes, d}, {{pair, pair->output[d]}, bytes, d}};
        const auto nccl_setup = elapsed(start);
        start = Clock::now();
        auto stage = std::make_unique<Staging>();
        stage->prepare(bytes);
        const auto pinned_setup = elapsed(start);
        std::array<std::vector<std::uint32_t>, 2> source;
        std::vector<std::uint32_t> result(bytes / 4);
        for (auto& input : source) input.resize(bytes / 4);
        std::array<unsigned, samples> first{};
        std::fill_n(first.begin(), samples / 2, 1u);
        std::shuffle(first.begin(), first.end(), rng);
        struct Sample { unsigned sample, order; bool pinned; Ns ns; };
        std::vector<Sample> records;
        records.reserve(samples * 2);
        for (unsigned i = 0; i < samples + warmup; ++i) {
            for (unsigned d = 0; d < 2; ++d)
                for (unsigned j = 0; j < bytes / 4; ++j)
                    source[d][j] = seed ^ (i << 24) ^ (d << 31) ^ (j * 2654435761u);
            const auto pinned_first = i < warmup ? i % 2 : first[i - warmup];
            for (unsigned order = 0; order < 2; ++order) {
                const bool pinned = (pinned_first ^ order) != 0;
                for (int d = 0; d < 2; ++d) {
                    check(cudaSetDevice(d) == cudaSuccess);
                    check(cudaMemcpyAsync(pair->input[d], source[d].data(), bytes,
                                          cudaMemcpyHostToDevice, pair->stream[d]) == cudaSuccess);
                    check(cudaMemsetAsync(pair->output[d], 0, bytes, pair->stream[d]) == cudaSuccess);
                    check(cudaStreamSynchronize(pair->stream[d]) == cudaSuccess);
                }
                start = Clock::now();
                if (pinned) {
                    try { stage->exchange(*pair, bytes); }
                    catch (...) {
                        // A failed event may leave an active host DMA endpoint.
                        // Terminate this isolated test without recycling storage.
                        std::cerr << "pinned exchange completion unconfirmed\n";
                        std::_Exit(2);
                    }
                } else {
                    NcclBatch batch(admitted, NcclBatch::Operation::exchange, ranks);
                    until([&] { return batch.poll(); });
                }
                const auto ns = elapsed(start);
                for (int d = 0; d < 2; ++d) {
                    check(cudaSetDevice(d) == cudaSuccess);
                    check(cudaMemcpy(result.data(), pair->output[d], bytes,
                                     cudaMemcpyDeviceToHost) == cudaSuccess);
                    check(result == source[1 - d]);
                }
                if (i >= warmup) records.push_back({i - warmup, order, pinned, ns});
            }
        }
        for (const auto& r : records) {
            const auto staged = r.pinned ? 2 * bytes : 0;
            std::cout << "{\"session\":" << session << ",\"seed\":" << seed
                      << ",\"bytes\":" << bytes << ",\"arm\":\"" << (r.pinned ? "pinned" : "nccl")
                      << "\",\"sample\":" << r.sample << ",\"order\":" << r.order
                      << ",\"warmup\":" << warmup << ",\"samples\":" << samples
                      << ",\"elapsed_ns\":" << r.ns << ",\"init_ns\":" << init_ns
                      << ",\"common_setup_ns\":" << common
                      << ",\"setup_ns\":" << common + (r.pinned ? pinned_setup : nccl_setup)
                      << ",\"payload_bytes\":" << 2 * bytes << ",\"verified_bytes\":" << 2 * bytes
                      << ",\"h2d_bytes\":" << staged << ",\"d2h_bytes\":" << staged
                      << ",\"pinned_bytes\":" << staged << ",\"nccl_version\":" << nccl
                      << ",\"runtime_version\":" << runtime << ",\"driver_version\":" << driver
                      << ",\"peer_capable_01\":" << p01 << ",\"peer_capable_10\":" << p10 << "}\n";
        }
    }
}
