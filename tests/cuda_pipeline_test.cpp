#include <axon/cuda_pipeline.hpp>
#include <cuda.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cstdint>
#include <iostream>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Pipeline = axon::experimental::CudaGemmPipeline;
using Clock = std::chrono::steady_clock;
using Matrix = std::vector<float>;

void expect(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("pipeline test failed at line " + std::to_string(loc.line()));
}

template<class E = std::invalid_argument, class F>
void rejected(F call) {
    try { call(); } catch (const E&) { return; }
    throw std::runtime_error("invalid pipeline argument was accepted");
}

void validate_arguments() {
    const Matrix b(15, 1);
    const auto bytes = Pipeline::required_bytes(4, 3, 5, 2);
    expect(bytes == 4 * 1024 * 1024 + sizeof(float) * (2 * 15 + 4 * (12 + 20)));
    rejected([] { (void)Pipeline::required_bytes(0, 3, 5, 2); });
    rejected([] { (void)Pipeline::required_bytes(4, 3, 5, 0); });
    rejected([] { (void)Pipeline::required_bytes(4, 3, 5, 3); });
    rejected([] { (void)Pipeline::required_bytes(SIZE_MAX, 3, 5, 1); });
    rejected<std::length_error>([] { (void)Pipeline::required_bytes(INT_MAX, INT_MAX, INT_MAX, 2); });
    rejected([&] { Pipeline p(-1, 4, 3, 5, b, 2, bytes); });
    rejected([&] { Pipeline p(0, 4, 3, 5, std::span(b).first(14), 2, bytes); });
    rejected<std::length_error>([&] { Pipeline p(0, 4, 3, 5, b, 2, bytes - 1); });
}

void exercise(unsigned m, unsigned k, unsigned n, unsigned slots) {
    CUcontext before{}, after{};
    expect(cuCtxGetCurrent(&before) == CUDA_SUCCESS);
    {
        Matrix b(k * n);
        for (unsigned i = 0; i < b.size(); ++i) b[i] = int(i % 7) - 3;
        const auto original = b;
        Pipeline p(0, m, k, n, b, slots, Pipeline::required_bytes(m, k, n, slots));
        std::fill(b.begin(), b.end(), 0.f);
        Matrix a(m * k + m * n + 1, 7), c(m * n, -1);
        rejected([&] { p.run({}, c); });
        rejected([&] { p.run(std::span(a).first(m * k + 1), c); });
        rejected([&] { p.run(std::span(a).first(m * k), std::span(c).first(m * n - 1)); });
        rejected([&] { p.run(std::span(a).first(m * k), std::span(a).subspan(m * k - 1, m * n)); });
        rejected([&] { p.run(std::span(a).subspan(m * n - 1, m * k), std::span(a).first(m * n)); });
        expect(std::all_of(c.begin(), c.end(), [](float v) { return v == -1; }));
        expect(std::all_of(a.begin(), a.end(), [](float v) { return v == 7; }));
        unsigned iteration = 0;
        for (unsigned batch : {1u, 2u, 3u, 9u, 4u, 1u}) {
            ++iteration;
            // Adjacent spans are valid. Rebind both input and output on each run.
            Matrix storage(batch * (m * k + m * n), -999);
            auto x = std::span(storage).first(batch * m * k);
            auto y = std::span(storage).last(batch * m * n);
            for (unsigned i = 0; i < x.size(); ++i)
                x[i] = int((i * 13 + iteration * 17 + i / (m * k)) % 29) - 14;
            auto copy = storage;
            p.run(x, y);
            expect(std::equal(x.begin(), x.end(), copy.begin()));
            for (unsigned row = 0; row < m * batch; ++row)
                for (unsigned col = 0; col < n; ++col) {
                    float ref = 0;
                    for (unsigned h = 0; h < k; ++h)
                        ref += x[row * k + h] * original[h * n + col];
                    expect(ref == y[row * n + col]);
                }
            expect(cuCtxGetCurrent(&after) == CUDA_SUCCESS && before == after);
        }
    }
    expect(cuCtxGetCurrent(&after) == CUDA_SUCCESS && before == after);
}

void asynchronous(unsigned slots) {
    constexpr unsigned m = 7, k = 3, n = 2, count = 5;
    Matrix b(k * n, 1.f), input(count * m * k), out(count * m * n);
    const auto fixed = Pipeline::required_bytes(m, k, n, slots);
    const auto extra = sizeof(float) * (input.size() + out.size());
    Pipeline p(0, m, k, n, b, slots, fixed + extra);
    expect(p.async_bytes() == 0);
    rejected([&] { (void)p.submit({}); });
    rejected([&] { (void)p.submit(std::span(input).first(1)); });
    rejected<std::length_error>([&] { (void)p.submit(Matrix((count+1) * m * k)); });
    expect(p.async_bytes() == 0);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = float(i / k + 1);
    p.run(input, out);
    const auto ticket = p.submit(input);
    std::fill(input.begin(), input.end(), -99.f);
    rejected<std::logic_error>([&] { (void)p.submit(input); });
    rejected<std::logic_error>([&] { p.run(input, out); });
    rejected([&] { (void)p.wait(ticket + 1); });
    const auto result = p.wait(ticket);
    expect(result.size() == out.size() && std::equal(result.begin(), result.end(), out.begin()));
    expect(p.done(ticket) && p.wait(ticket).data() == result.data() && p.async_bytes() == extra);
    p.release(ticket);
    rejected([&] { p.release(ticket); });
    const auto next = p.submit(std::span(input).first(m * k));
    expect(next != ticket);
    rejected([&] { (void)p.done(ticket); });
    expect(p.wait(next)[0] == -99.f * k && p.async_bytes() == extra);
    p.release(next);
    rejected([&] { p.reserve_async(0); });
    rejected<std::length_error>([&] { p.reserve_async(count, 0); });
    p.reserve_async(count);
    rejected<std::length_error>([&] { p.reserve_async(count+1); });
    const auto pinned = p.submit(input);
    rejected<std::logic_error>([&] { p.reserve_async(1); });
    expect(p.wait(pinned).back() == -99.f * k);
    p.release(pinned);
    p.release(p.submit(input)); // discard before waiting
    (void)p.submit(input); // destructor joins a running worker
}

void duplex() {
    constexpr unsigned m = 37, k = 13, n = 23, capacity = 129;
    Matrix b(k*n), a(capacity*m*k);
    for (unsigned i = 0; i < b.size(); ++i) b[i] = int(i%13)-6;
    for (unsigned i = 0; i < a.size(); ++i) a[i] = int((i/(m*k) + i*7)%151)-75;
    const auto extra = capacity*m*(k+n)*sizeof(float);
    Pipeline p(0,m,k,n,b,2,Pipeline::required_bytes(m,k,n,2)+extra);
    using Mode = Pipeline::TransferMode;
    p.reserve_async(capacity, SIZE_MAX, Mode::duplex);
    expect(p.async_bytes() == extra);
    rejected<std::length_error>([&] { p.reserve_async(capacity+1, SIZE_MAX, Mode::duplex); });
    for (auto batch : {1u,2u,3u,capacity,127u,4u}) {
        auto ticket = p.submit(std::span(a).first(batch*m*k));
        rejected<std::logic_error>([&] { p.reserve_async(1); });
        auto result = p.wait(ticket);
        expect(result.size() == batch*m*n);
        for (unsigned row = 0; row < batch*m; ++row)
            for (unsigned col = 0; col < n; ++col) {
                float ref = 0;
                for (unsigned h = 0; h < k; ++h)
                    ref += a[row*k+h]*b[h*n+col];
                expect(result[row*n+col] == ref);
            }
        p.release(ticket);
    }
    p.release(p.submit(a));
    (void)p.submit(a);  // destructor must wait for all three streams
}

// Dense, exact FP32 dot products. Use three source frames and a unique tag
// per matrix so stale slot contents are detectable even after several wraps.
void bench(unsigned n, unsigned seed) {
    constexpr unsigned batch = 1000;
    const auto size = n * n;
    Matrix inputs(batch * size), outputs(batch * size), b(size), ref(3 * size);
    for (unsigned block = 0; block < 6; ++block) {
        std::mt19937 rng(seed + block);
        for (auto& v : b) v = int(rng() % 15) - 7;
        b[0] = 1;
        std::fill(ref.begin(), ref.end(), 0.f);
        for (unsigned frame = 0; frame < 3; ++frame) {
            float* a = inputs.data() + frame * size;
            for (unsigned j = 0; j < size; ++j) a[j] = int(rng() % 15) - 7;
            a[0] = 0;
            for (unsigned i = 0; i < n; ++i)
                for (unsigned k = 0; k < n; ++k)
                    for (unsigned j = 0; j < n; ++j)
                        ref[frame * size + i * n + j] += a[i * n + k] * b[k * n + j];
        }
        for (unsigned i = 3; i < batch; ++i)
            std::copy_n(inputs.data() + (i % 3) * size, size, inputs.data() + i * size);
        for (unsigned i = 0; i < batch; ++i) inputs[i * size] = float(i + 1);

        // The first CUDA initialization and cuBLAS module load can dwarf a
        // complete small batch. Warm both paths before alternating order.
        if (block == 0) {
            for (unsigned slots : {1u, 2u}) {
                Pipeline warm(0, n, n, n, b, slots, Pipeline::required_bytes(n, n, n, slots));
                warm.run(std::span(inputs).first(3 * size), std::span(outputs).first(3 * size));
            }
        }
        for (unsigned order = 0; order < 2; ++order) {
            const unsigned slots = 1 + ((block + order) % 2);
            const auto bytes = Pipeline::required_bytes(n, n, n, slots);
            std::fill(outputs.begin(), outputs.end(), 1.e30f);
            const auto begin = Clock::now();
            Clock::time_point ready, done;
            {
                Pipeline pipeline(0, n, n, n, b, slots, bytes);
                ready = Clock::now();
                pipeline.run(inputs, outputs);
                done = Clock::now();
            }
            const auto end = Clock::now();
            for (unsigned i = 0; i < batch; ++i) {
                const auto* expected = ref.data() + (i % 3) * size;
                for (unsigned j = 0; j < size; ++j) {
                    const auto value = expected[j] + (j < n ? (i + 1) * b[j] : 0.f);
                    expect(outputs[i * size + j] == value);
                }
            }
            auto ns = [](auto d) { return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); };
            std::cout << block << ',' << order << ',' << n << ',' << batch << ',' << slots << ','
                      << seed + block << ',' << bytes << ',' << ns(ready - begin) << ',' << ns(done - ready)
                      << ',' << ns(end - done) << ',' << ns(end - begin) << ',' << batch * size << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    unsigned seed = 1729;
    if (argc > 3 || (argc > 1 && std::string_view(argv[1]) != "--bench"))
        throw std::invalid_argument("cuda_pipeline_test [--bench [SEED]]");
    if (argc == 3) {
        std::string_view text = argv[2];
        const auto end = text.data() + text.size();
        auto [p, ec] = std::from_chars(text.data(), end, seed);
        if (ec != std::errc{} || p != end || seed > UINT_MAX - 5)
            throw std::invalid_argument("invalid seed");
    }
    validate_arguments();
    const auto status = cuInit(0);
    if (status == CUDA_ERROR_NO_DEVICE) return 77;
    expect(status == CUDA_SUCCESS);
    int count{};
    expect(cuDeviceGetCount(&count) == CUDA_SUCCESS);
    if (!count) return 77;
    if (argc == 1) {
        duplex();
        for (unsigned slots : {1u, 2u}) {
            asynchronous(slots);
            exercise(1, 1, 1, slots);
            exercise(7, 13, 1, slots);
            exercise(7, 13, 5, slots);
            exercise(32, 32, 32, slots);
        }
        std::cout << "pipeline tests passed\n";
    } else {
        std::cout << "block,order,side,calls,slots,seed,peak_bytes,setup_ns,run_ns,release_ns,"
                     "total_ns,verified_elements\n";
        bench(32, seed);
        bench(256, seed);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
