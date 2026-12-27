#include <axon/db/worker.hpp>

#include <array>
#include <atomic>
#include <stdexcept>

using namespace axon::db;
using namespace std::chrono_literals;

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("driver extension contract violated");
}

std::atomic<int> opened{}, executed{}, commits{}, destroyed{};
struct Simulated final : Session {
    bool tx{};
    Result query(std::string_view sql, std::span<const Value> values) override {
        require(tx && sql == "INSERT INTO t VALUES (?,?)" && values.size() == 2);
        ++executed;
        return Result(0, {}, 1);
    }
    void begin() override {
        require(!tx);
        tx = true;
    }
    void commit() override {
        require(tx);
        tx = false;
        if (++commits == 1) throw Error("lost acknowledgement", {}, ErrorCode::unknown);
    }
    void rollback() override { tx = false; }
    bool reset() noexcept override { return !tx; }
    Capabilities capabilities() const noexcept override {
        return {Support::emulated, Support::emulated, Support::emulated};
    }
    ~Simulated() override { ++destroyed; }
};
std::unique_ptr<Session> open(const PoolOptions&) {
    ++opened;
    return std::make_unique<Simulated>();
}
} // namespace

int main() {
    Pool pool({.driver = Driver::custom, .factory = open});
    {
        Worker<int> worker(pool, "INSERT INTO t VALUES (:a,:b)",
                           [](int i) { return std::array<Row, 2>{Row{i, i}, Row{i + 1, i + 1}}; });
        auto send = [&](int input) {
            auto ctx = axon::context::for_timeout(2s);
            require(worker.try_submit(ctx, input).has_value());
            while (axon::clock::now() < ctx.deadline) {
                if (auto done = worker.try_take()) return done->outcome.value();
                std::this_thread::yield();
            }
            throw std::runtime_error("missing DB completion");
        };
        require(send(1).state == WriteState::unknown);
        require(opened == 1 && commits == 1 && executed == 2 && destroyed == 1);
        auto next = send(3);
        require(next.state == WriteState::committed && next.affected == 2);
        require(opened == 2 && commits == 2 && executed == 4);
    }
    require(pool.stats().idle == 1 && pool.stats().checked_out == 0);
}
