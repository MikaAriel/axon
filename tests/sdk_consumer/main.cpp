#include <axon/axon.hpp>

#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

#if EXPECT_LOCAL != defined(AXON_HAS_LOCAL)
#error "Local capability does not match the linked SDK"
#endif
#if EXPECT_BULK != defined(AXON_HAS_BULK)
#error "Bulk capability does not match the linked SDK"
#endif
#if defined(EXPECT_DB) && EXPECT_DB != defined(AXON_HAS_DB)
#error "Database capability does not match the linked SDK"
#endif
#if defined(EXPECT_SHM) && EXPECT_SHM != defined(AXON_HAS_SHM_SLOTS)
#error "Shared slot capability does not match the linked SDK"
#endif

// Use argument-dependent lookup to ensure the YAML loader is absent without Bulk.
namespace axon::bulk { struct TestPath : std::string {}; }
template<class T> concept HasYamlLoader = requires(T path) { load_config(path, path); };
static_assert(HasYamlLoader<axon::bulk::TestPath> == bool(EXPECT_BULK));

#if EXPECT_LOCAL || EXPECT_BULK
template<class Endpoint>
bool roundtrip(const axon::bulk::Config& cfg) {
    Endpoint peer(cfg, [](axon::context, axon::bulk::Bytes bytes) { return bytes.size(); });
    auto frame = peer.prepare(8, [](auto) {});
    auto pending = peer.ask({axon::clock::now() + std::chrono::seconds(5)}, std::move(frame));
    return pending && pending->get().value().reply == 8;
}
#endif

int main() {
#ifdef AXON_HAS_SHM_SLOTS
    try {
        axon::bulk::SlotHub invalid({}, 1, {});
        return 23;
    } catch (const std::invalid_argument&) {}
#endif
    auto shape = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, 16);
    shape.m = shape.k = 16;
    if (axon::device::recommend({shape}).frame_payload_bytes != 1024) return 22;
#ifdef AXON_HAS_DB
    if (!axon::db::available(axon::db::Driver::custom)) return 20;
#ifdef AXON_WITH_SQLITE
    axon::db::Pool sql({.driver=axon::db::Driver::sqlite, .database=":memory:"});
    if (sql.acquire().query("SELECT 42").get<int>(0,0)!=42) return 21;
#endif
#endif
    axon::task::PeriodicTimer timer(axon::clock::now(), std::chrono::milliseconds(1));
    const auto release = timer.wait();
    if (!release || timer.next_release() != release->deadline) return 10;
    axon::RuntimeOptions options;
    options.optimization = axon::Optimization::manual;
    options.backend = axon::Parallel::serial;
    axon::Runtime runtime(options);
    runtime.initialize();
#if EXPECT_LOCAL || EXPECT_BULK
    static_assert(sizeof(axon::task::NumericPipeline) > 0);
    axon::bulk::Config cfg;
    cfg.target = "sdk";
    axon::bulk::validate(cfg);
#if EXPECT_LOCAL
    if (!roundtrip<axon::bulk::LocalPeer>(cfg)) return 1;
#endif
#if EXPECT_BULK
    if (!roundtrip<axon::bulk::Peer>(cfg)) return 2;
#endif
#if EXPECT_LOCAL && EXPECT_BULK
    auto remote = cfg;
    remote.transport = axon::bulk::Transport::grpc;
    remote.target = "192.0.2.1:1234";
    axon::bulk::validate(remote);
    try {
        axon::bulk::local::validate(remote);
        return 4;
    } catch (const std::invalid_argument&) {}
#endif
    cfg.inline_bytes = cfg.max_bytes + 1;
    try {
        axon::bulk::validate(cfg);
        return 3;
    } catch (const std::invalid_argument&) {}
#endif
}
