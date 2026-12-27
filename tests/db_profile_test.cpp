#include <axon/db/profile.hpp>
#include <fstream>
#include <stdexcept>
#include <sys/stat.h>

namespace {
using namespace axon::db;
namespace fs = std::filesystem;

void check(bool valid) {
    if (!valid) throw std::runtime_error("unexpected database profile result");
}
struct Scratch {
    fs::path dir;
    Scratch() {
        char path[] = "/tmp/axon-db-profile.XXXXXXXX";
        if (!mkdtemp(path)) throw std::runtime_error("temporary profile directory failed");
        dir = path;
    }
    ~Scratch() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }
};
} // namespace

int main() {
    BatchProfileKey key{.driver = Driver::postgresql,
                        .client_version = 160016,
                        .server_version = 160016,
                        .storage = 1,
                        .durability = 1,
                        .row_bytes = 16,
                        .pipeline = true,
                        .pipeline_bytes = 1 << 20};
    std::vector<BatchSample> data{{1, false, std::vector<std::uint64_t>(20, 1000)},
                                  {4, false, std::vector<std::uint64_t>(20, 2000)},
                                  {4, true, std::vector<std::uint64_t>(20, 1200)}};
    data[2].elapsed_ns[0] = 5000;
    data[2].elapsed_ns[1] = 3200;
    BatchPolicy policy{.profile = axon::Profile::throughput};
    auto best = select_batch(key, data, policy);
    check(best.rows == 4 && best.pipeline && best.measured && best.median_ns == 1200 && best.p95_ns == 3200);
    check(select_batch(key, data, {.profile = axon::Profile::latency}).rows == 1);
    check(select_batch(key, data, {.profile = axon::Profile::embedded}).rows == 1);
    policy.max_p95_ns = 3000;
    auto serial = select_batch(key, data, policy);
    check(serial.rows == 4 && !serial.pipeline);
    policy.row_interval_ns = 500;
    check(select_batch(key, data, policy).rows == 1);
    policy.max_p95_ns = 999;
    check(!select_batch(key, data, policy).rows && !select_batch(key, {}, policy).rows);
    policy.max_p95_ns = 0;
    policy.row_interval_ns = UINT64_MAX;
    check(select_batch(key, data, policy).rows == 1);
    policy.row_interval_ns = 0;
    policy.max_payload_bytes = 63;
    check(select_batch(key, data, policy).rows == 1);
    policy.max_payload_bytes = 15;
    check(!select_batch(key, data, policy).rows);
    policy.max_payload_bytes = 64;
    PoolOptions opts{.dsn = "never-stored"};
    check(configure_batch(opts, key, data, policy).pipeline && opts.pipeline_rows == 4);
    opts.pipeline_rows = 0;
    check(!configure_batch(opts, key, data, policy).pipeline && !opts.pipeline_rows);
    opts.pipeline_rows = 64;
    opts.pipeline_bytes = 127;
    check(!configure_batch(opts, key, data, policy).pipeline && !opts.pipeline_rows);
    opts.driver = Driver::sqlite;
    try {
        (void)configure_batch(opts, key, data, policy);
        check(false);
    } catch (const std::invalid_argument&) {
    }

    Scratch temp;
    check(save_batch_profile(temp.dir, key, data));
    auto loaded = load_batch_profile(temp.dir, key);
    check(loaded.size() == 3 && loaded[2].elapsed_ns == data[2].elapsed_ns);
    check(select_batch(key, loaded, policy).pipeline);
    for (auto member : {&BatchProfileKey::client_version, &BatchProfileKey::server_version,
                        &BatchProfileKey::storage, &BatchProfileKey::durability}) {
        auto mismatch = key;
        ++(mismatch.*member);
        check(load_batch_profile(temp.dir, mismatch).empty());
    }
    auto changed = key;
    changed.row_bytes *= 2;
    check(load_batch_profile(temp.dir, changed).empty());
    changed = key;
    changed.driver = Driver::sqlite;
    check(!save_batch_profile(temp.dir, changed, data));
    check(!save_batch_profile(temp.dir, key, {}));
    auto path = fs::directory_iterator(temp.dir)->path();
    check(!chmod(path.c_str(), 0644) && load_batch_profile(temp.dir, key).empty());
    check(!chmod(path.c_str(), 0600));
    {
        std::ofstream(path, std::ios::app) << "damage";
    }
    check(load_batch_profile(temp.dir, key).empty());
    check(save_batch_profile(temp.dir, key, data));
    fs::rename(path, temp.dir / "other");
    fs::create_symlink("other", path);
    check(load_batch_profile(temp.dir, key).empty());
    fs::remove(path);
    check(!chmod(temp.dir.c_str(), 0755) && !save_batch_profile(temp.dir, key, data));
    check(!chmod(temp.dir.c_str(), 0700));
    data[1].elapsed_ns[0] = 0;
    check(!save_batch_profile(temp.dir, key, data));
    check(!select_batch(key, data, policy).measured && select_batch(key, data, policy).rows == 1);
}
