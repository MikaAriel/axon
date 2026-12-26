#include <axon/net/slot_hub.hpp>

#include "net/constraints.hpp"

#include <array>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace axon::bulk {
namespace {
auto rejected(status reason) {
    return std::unexpected(failure{reason, delivery::not_sent});
}

// A ticket lives on the publishing thread until the worker completes, or
// until that thread removes its still-queued ticket under the worker lock.
struct Ticket {
    enum { queued, active, complete } phase = complete;
    std::size_t index{};
    result<LoanReply>* outcome{};
    Frame frame;
};
struct Job {
    context ctx;
    Ticket* ticket;
};
std::optional<status> interrupted(const context& ctx) {
    if (ctx.stop.stop_requested()) return status::cancelled;
    if (clock::now() >= ctx.deadline) return status::expired;
    return {};
}
}

struct SlotHub::State {
    struct Worker {
        std::unique_ptr<TrustedSlots> slots;
        std::vector<Job, memory::BudgetAllocator<Job>> inbox;
        std::mutex mutex;
        std::condition_variable ready;
        std::condition_variable_any completed;
        std::size_t count{}, queued_bytes{};
        bool closed{};
        std::jthread thread;

        Worker(std::unique_ptr<TrustedSlots> endpoint, std::size_t count,
               const std::shared_ptr<memory::MemoryBudget>& budget)
            : slots(std::move(endpoint)), inbox(count, memory::BudgetAllocator<Job>{budget}),
              thread([this] { run(); }) {}
        ~Worker() { close(); }
        void close() noexcept {
            {
                std::lock_guard lock(mutex);
                closed = true;
            }
            ready.notify_one();
            slots->interrupt();
        }
        // All mutations are under the same lock as the queued -> active
        // transition. Compact at most 31 entries, retaining FIFO order.
        Job remove(std::size_t index) {
            Job job = std::move(inbox[index]);
            queued_bytes -= job.ticket->frame.bytes().size();
            --count;
            for (auto i = index; i < count; ++i) {
                inbox[i] = std::move(inbox[i + 1]);
                inbox[i].ticket->index = i;
            }
            inbox[count] = {};
            return job;
        }
        void reject_queued(std::size_t index, status reason) {
            auto* ticket = remove(index).ticket;
            ticket->frame = {};
            *ticket->outcome = rejected(reason);
            ticket->phase = Ticket::complete;
        }
        void submit(context ctx, const Frame& frame, Ticket& ticket, result<LoanReply>& output) {
            std::lock_guard lock(mutex);
            if (closed || slots->quarantined()) { output = rejected(status::closed); return; }
            if (auto reason = interrupted(ctx)) { output = rejected(*reason); return; }
            const auto bytes = frame.bytes().size();
            if (bytes > detail::pending_bytes) { output = rejected(status::invalid); return; }
            auto full = [&] { return count == inbox.size() || bytes > detail::pending_bytes - queued_bytes; };
            if (full()) {
                // An expired publisher might still be awaiting another target.
                const auto before = count;
                for (auto i = count; i > 0; --i) {
                    if (auto reason = interrupted(inbox[i - 1].ctx)) reject_queued(i - 1, *reason);
                }
                if (count != before) completed.notify_all();
                if (full()) { output = rejected(status::busy); return; }
            }
            ticket = {Ticket::queued, count, &output, frame};
            inbox[count++] = {ctx, &ticket};
            queued_bytes += bytes;
            ready.notify_one();
        }
        void wait(context ctx, Ticket& ticket) {
            std::unique_lock lock(mutex);
            const auto done = [&] { return ticket.phase == Ticket::complete; };
            if (done() || completed.wait_until(lock, ctx.stop, ctx.deadline, done)) return;
            if (ticket.phase == Ticket::queued) {
                reject_queued(ticket.index, ctx.stop.stop_requested() ? status::cancelled : status::expired);
                return;
            }
            // The active transport observes the same deadline and stop token.
            // Wait for its real delivery state before releasing output storage.
            completed.wait(lock, done);
        }
        result<LoanReply> send(context ctx, Frame& frame) {
            auto bytes = frame.bytes();
            auto published = slots->publish(ctx, bytes.size(), [&bytes](auto dst) {
                std::memcpy(dst.data(), bytes.data(), bytes.size());
            });
            frame = {}; // The reader now uses the mapping. No frame lease is needed for the ACK.
            if (!published) return std::unexpected(published.error());
            auto ack = slots->acknowledge(ctx);
            if (!ack) ack.error().sent = delivery::uncertain;
            return ack;
        }
        void run() {
            for (;;) {
                Job job;
                {
                    std::unique_lock lock(mutex);
                    ready.wait(lock, [&] { return count || closed; });
                    if (closed) {
                        while (count) reject_queued(count - 1, status::closed);
                        completed.notify_all();
                        return;
                    }
                    job = remove(0);
                    job.ticket->phase = Ticket::active;
                }
                auto reply = send(job.ctx, job.ticket->frame);
                {
                    std::lock_guard lock(mutex);
                    *job.ticket->outcome = std::move(reply);
                    job.ticket->phase = Ticket::complete;
                }
                completed.notify_all();
            }
        }
    };
    using Ptr = std::shared_ptr<Worker>;
    std::vector<Ptr, memory::BudgetAllocator<Ptr>> workers;
    std::mutex dispatch;

    State(std::vector<std::unique_ptr<TrustedSlots>> producers, std::size_t count,
          const std::shared_ptr<memory::MemoryBudget>& budget)
        : workers(memory::BudgetAllocator<Ptr>{budget}) {
        workers.reserve(producers.size());
        for (auto& sender : producers)
            workers.push_back(std::allocate_shared<Worker>(memory::BudgetAllocator<Worker>{budget},
                                                         std::move(sender), count, budget));
    }
};

SlotHub::SlotHub(std::vector<std::unique_ptr<TrustedSlots>> producers, std::size_t count,
                 std::shared_ptr<memory::MemoryBudget> budget) {
    if (!budget || !count || count > detail::max_pending ||
        producers.empty() || producers.size() > max_subscribers)
        throw std::invalid_argument("invalid hub limits or budget");
    for (const auto& p : producers)
        if (!p || !p->idle_producer()) throw std::invalid_argument("expected idle slot producer");
    state_ = std::allocate_shared<State>(memory::BudgetAllocator<State>{budget},
                                         std::move(producers), count, budget);
}
SlotHub::~SlotHub() { close(); }
std::size_t SlotHub::subscribers() const noexcept { return state_->workers.size(); }
std::expected<void, status> SlotHub::publish(context ctx, const Frame& frame,
                                            std::span<result<LoanReply>> outcomes) {
    if (frame.bytes().empty() || outcomes.size() != subscribers()) return std::unexpected(status::invalid);
    std::array<Ticket, max_subscribers> tickets{};
    {
        // Serialize only admission. All workers can be awaiting ACKs independently.
        std::lock_guard lock(state_->dispatch);
        for (std::size_t i = 0; i < subscribers(); ++i)
            state_->workers[i]->submit(ctx, frame, tickets[i], outcomes[i]);
    }
    for (std::size_t i = 0; i < subscribers(); ++i)
        state_->workers[i]->wait(ctx, tickets[i]);
    return {};
}
void SlotHub::close() noexcept {
    std::lock_guard lock(state_->dispatch);
    for (auto& worker : state_->workers) worker->close();
}
}  // namespace axon::bulk
