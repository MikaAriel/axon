#include <axon/runtime.hpp>
#include <axon/task/pipeline.hpp>
#ifdef AXON_TEST_LOCAL
#include <axon/net/local.hpp>
#endif
#ifdef AXON_TEST_BULK
#include <axon/net/peer.hpp>
#endif

#include <array>
#include <cstring>
#include <latch>
#include <source_location>

namespace {
using namespace axon;
using namespace axon::bulk;
using namespace std::chrono_literals;

void check(bool value, std::source_location line = std::source_location::current()) {
    if (!value) throw std::runtime_error("pipeline line " + std::to_string(line.line()));
}
context ctx() { return {axon::clock::now() + 5s}; }

template<class Endpoint> void typed(Runtime& runtime) {
    const std::array<float,6> padded{1,2,0,3,4,0};
    const math::MatrixView<float> a{padded, 2, 2, 3};
    std::array<float,4> out{};
    auto plan = runtime.prepare_matmul(a, a, out);
    check(plan.options().slots == 1);
    try { task::NumericPipeline bad(plan, 0); check(false); }
    catch (const std::invalid_argument&) {}
    task::NumericPipeline pipeline(plan, 2);
    check(pipeline.max_in_flight() == 2);
    Config cfg;
    cfg.target = "pipeline-typed";
    cfg.frame_pool = {{128, 2, 2}};
    cfg.request_slots = 2;
    std::latch entered(1), release(1);
    Endpoint slow(cfg, [&](context, Bytes) {
        entered.count_down();
        release.wait();
        return 1;
    });
    Endpoint fast(cfg, [](context, Bytes bytes) {
        std::array<float,4> product;
        if (bytes.size() != sizeof(product)) return 0;
        std::memcpy(product.data(), bytes.data(), bytes.size());
        return product == std::array<float,4>{7,10,15,22} ? 2 : 0;
    });
    auto first = std::async(std::launch::async, [&] { return pipeline.execute(slow, ctx(), a, a); });
    entered.wait();
    std::optional<int> code;
    auto second = pipeline.execute(fast, ctx(), a, a, &code);
    release.count_down();
    check(first.get().value().reply == 1 && second.value().reply == 2 && code == AXON_OK);
    auto wrong = a;
    wrong.stride = 2;
    auto bad = pipeline.execute(fast, ctx(), wrong, a, &code);
    check(!bad && bad.error().sent == delivery::not_sent && !code);
    // Preserve the old strict span path.
    check(!pipeline.execute<float>(fast, ctx(), padded, padded));

    // These are well-sized spans but the FFT source overlaps its table.
    std::array<double,8> shared{};
    auto fft_options = numeric_options(AXON_NUMERIC_FFT, 64, 4);
    fft_options.twiddles = shared.data();
    fft_options.twiddle_count = 4;
    task::NumericPipeline fft(runtime.prepare_numeric(fft_options));
    auto alias = fft.execute<double>(fast, ctx(), shared, {}, &code);
    check(!alias && alias.error().sent == delivery::not_sent && code == AXON_ALIAS);
    check(!fast.frame_pool_stats()->in_use_blocks);
}

template<class Endpoint> void run(Runtime& runtime) {
    auto options = numeric_options(AXON_NUMERIC_MATMUL, 32, 1);
    options.m = 2;
    options.k = 3;
    options.provider = AXON_NUMERIC_AXON;
    task::NumericPipeline gemv(runtime.prepare_numeric(options));
    const std::array<float,6> a{1,2,3,4,5,6};
    const std::array<float,3> b{1,2,3};
    check(gemv.output_bytes() == 2 * sizeof(float));

    Config cfg;
    cfg.target = "pipeline";
    cfg.frame_pool = {{128, 2, 2}};
    cfg.request_slots = 2;
    cfg.trace_transfers = true;
    std::latch entered(1), release(1);
    std::atomic<unsigned> calls{};
    Endpoint peer(cfg, [&](context, Bytes bytes) -> std::uint64_t {
        const unsigned serial = ++calls;
        if (serial == 1) {
            entered.count_down();
            auto self = gemv.execute<float>(peer, ctx(), a, b);
            check(!self && self.error().reason == status::invalid);
            release.wait();
            std::array<float,2> out;
            check(bytes.size() == sizeof(out));
            std::memcpy(out.data(), bytes.data(), sizeof(out));
            check(out[0] == 14 && out[1] == 32);
        } else {
            std::array<double,8> values{};
            check(bytes.size() == sizeof(values));
            std::memcpy(values.data(), bytes.data(), sizeof(values));
            for (unsigned i = 0; i < 8; ++i) check(values[i] == (i % 2 ? 0 : 1));
        }
        return serial;
    });
    // Failure, short writes and cancellation during a producer must discard the output.
    auto short_write = task::prepare_checked(peer, ctx(), 4, [](auto) { return 3u; });
    check(!short_write && short_write.error() == status::invalid);
    auto failed = task::prepare_checked(peer, ctx(), 4, [](auto) -> std::expected<std::size_t,status> {
        return std::unexpected(status::internal);
    });
    check(!failed && failed.error() == status::internal);
    std::stop_source stop;
    auto cancelled = task::prepare_checked(peer, {ctx().deadline, stop.get_token()}, 4, [&](auto) {
        stop.request_stop();
        return 4u;
    });
    check(!cancelled && cancelled.error() == status::cancelled);
    check(!peer.frame_pool_stats()->in_use_blocks && !calls);
    auto alias = gemv.execute<float>(peer, ctx(), a, std::span(a).first(3));
    check(!alias && alias.error().reason == status::invalid);
    auto invalid = gemv.execute<float>(peer, ctx(), a, {});
    check(!invalid && invalid.error().sent == delivery::not_sent);
    auto expired = gemv.execute<float>(peer, {axon::clock::now()}, a, b);
    check(!expired && expired.error().reason == status::expired);

    auto first = std::async(std::launch::async, [&] { return gemv.execute<float>(peer, ctx(), a, b); });
    entered.wait();
    auto busy = gemv.execute<float>(peer, ctx(), a, b);
    check(!busy && busy.error().reason == status::busy);
    release.count_down();
    check(first.get().value().reply == 1);

    options = numeric_options(AXON_NUMERIC_FFT, 64, 4);
    options.provider = AXON_NUMERIC_AXON;
    task::NumericPipeline fft(runtime.prepare_numeric(options));
    const std::array<double,8> impulse{1};
    check(fft.execute<double>(peer, ctx(), impulse).value().reply == 2);
    check(peer.diagnostics().local == 2 && !peer.frame_pool_stats()->in_use_blocks);
    options.inplace = 1;
    try { task::NumericPipeline bad(runtime.prepare_numeric(options)); check(false); }
    catch (const std::invalid_argument&) {}
}
}

int main() {
    axon::RuntimeOptions options;
    options.optimization = axon::Optimization::manual;
    options.backend = axon::Parallel::serial;
    axon::Runtime runtime(options);
    runtime.initialize();
#ifdef AXON_TEST_LOCAL
    run<axon::bulk::LocalPeer>(runtime);
    typed<axon::bulk::LocalPeer>(runtime);
#endif
#ifdef AXON_TEST_BULK
    run<axon::bulk::Peer>(runtime);
    typed<axon::bulk::Peer>(runtime);
#endif
}
