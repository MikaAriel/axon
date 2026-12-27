#pragma once
#include "../db.hpp"
#include "../task/slot_worker.hpp"

namespace axon::db {

enum class WriteState { committed, rejected, unknown };
struct WriteReceipt {
    WriteState state{};
    std::uint64_t affected{};
    std::optional<ErrorCode> error{};
    int native_code{};
};

// One SPSC producer and one dedicated DB thread. Each request is a small
// trivially copyable record or a reference into producer-owned fixed storage.
// The encoder runs on the DB thread and returns one Row or a range of Rows.
// A request owns any referenced storage until its completion is consumed.
template <class Record> class Worker {
    using Input = std::optional<Record>;
    using Queue = task::SlotWorker<Input, WriteReceipt>;
    Queue worker_;
    static task::SlotOptions validate(task::SlotOptions o) {
        if (o.realtime.scheduler != task::Scheduler::normal)
            throw std::invalid_argument("database I/O requires an ordinary worker thread");
        return o;
    }

public:
    template <class Encoder>
    Worker(Pool pool, std::string sql, Encoder encode, task::SlotOptions options = {})
        : worker_(validate(std::move(options)),
                  [pool = std::move(pool), sql = std::move(sql), encode = std::move(encode),
                   statement = std::optional<Statement>{}](const context&, const Input& input,
                                                           task::SlotTicket) mutable -> result<WriteReceipt> {
                      bool executing = false;
                      try {
                          if (!statement)
                              statement.emplace(pool.acquire(std::chrono::milliseconds(0)).prepare(sql));
                          if (!input) return WriteReceipt{};
                          auto rows = std::invoke(encode, *input);
                          std::span<const Row> batch;
                          if constexpr (std::is_same_v<decltype(rows), Row>)
                              batch = {&rows, 1};
                          else
                              batch = std::span<const Row>(rows);
                          if (batch.empty()) return WriteReceipt{WriteState::rejected, 0, ErrorCode::invalid};
                          executing = true;
                          const auto count = statement->execute_batch(batch);
                          return WriteReceipt{WriteState::committed, count};
                      } catch (const Error& e) {
                          const bool lost = e.code == ErrorCode::unknown || e.code == ErrorCode::connection;
                          if (lost) statement.reset(); // Only a subsequent request can reconnect.
                          return WriteReceipt{lost && executing ? WriteState::unknown : WriteState::rejected,
                                              0, e.code, e.native_code};
                      } catch (...) {
                          statement.reset();
                          return WriteReceipt{executing ? WriteState::unknown : WriteState::rejected, 0,
                                              executing ? ErrorCode::unknown : ErrorCode::invalid};
                      }
                  }) {
        // Setup is synchronous, before entering the periodic loop. Never reserve
        // a connection or prepare a statement on the producer thread.
        auto ticket = worker_.try_submit({clock::time_point::max()}, std::nullopt);
        if (!ticket) throw Error("database worker startup failed", {}, ErrorCode::connection);
        for (;;) {
            if (auto done = worker_.try_take()) {
                if (!done->outcome) throw Error("database worker startup failed", {}, ErrorCode::connection);
                auto& receipt = *done->outcome;
                if (receipt.error)
                    throw Error("database worker startup failed", {}, *receipt.error, receipt.native_code);
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    [[nodiscard]] auto try_submit(const context& ctx, const Record& record) noexcept {
        return worker_.try_submit(ctx, Input{record});
    }
    [[nodiscard]] auto try_take() noexcept { return worker_.try_take(); }
    [[nodiscard]] auto cancel(task::SlotTicket ticket) noexcept { return worker_.cancel(ticket); }
    [[nodiscard]] auto close() noexcept { return worker_.close(); }
    [[nodiscard]] auto reserved_bytes() const noexcept { return worker_.reserved_bytes(); }
};
} // namespace axon::db
