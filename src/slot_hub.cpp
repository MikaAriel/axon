#include <axon/net/slot_hub.hpp>
#include <axon/task/channel.hpp>

#include "net/constraints.hpp"

#include <array>
#include <condition_variable>
#include <cstring>
#include <mutex>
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
    std::size_t index;
};
using Inbox = task::channel<Job>;
}

struct SlotHub::State {
    struct Worker {
        std::unique_ptr<TrustedSlots> slots;
        memory::Reservation storage;
        Inbox inbox;
        std::mutex mutex;
        std::condition_variable_any completed;
        // One extra entry covers a dequeued job waiting for the mutex.
        std::array<Ticket*, detail::max_pending + 1> tickets{};
        std::size_t next{};
        std::jthread thread;

        Worker(std::unique_ptr<TrustedSlots> endpoint, std::size_t count,
               const std::shared_ptr<memory::MemoryBudget>& budget)
            : slots(std::move(endpoint)), storage(budget->reserve(Inbox::slot_bytes * count)),
              inbox(count, detail::pending_bytes), thread([this] { run(); }) {}
        ~Worker() { close(); }
        void close() noexcept {
            inbox.close();
            slots->interrupt();
        }
        void submit(context ctx, const Frame& frame, Ticket& ticket, result<LoanReply>& output) {
            std::lock_guard lock(mutex);
            if (slots->quarantined()) { output = rejected(status::closed); return; }
            if (ctx.stop.stop_requested()) { output = rejected(status::cancelled); return; }
            if (clock::now() >= ctx.deadline) { output = rejected(status::expired); return; }
            auto sent = inbox.try_send({ctx, next}, frame.bytes().size());
            if (!sent) { output = rejected(sent.error()); return; }
            ticket = {Ticket::queued, next, &output, frame};
            tickets[next] = &ticket;
            next = (next + 1) % tickets.size();
        }
        void wait(context ctx, Ticket& ticket) {
            std::unique_lock lock(mutex);
            const auto ready = [&] { return ticket.phase == Ticket::complete; };
            if (ready() || completed.wait_until(lock, ctx.stop, ctx.deadline, ready)) return;
            if (ticket.phase == Ticket::queued) {
                tickets[ticket.index] = nullptr;
                ticket.frame = {};
                *ticket.outcome = rejected(ctx.stop.stop_requested() ? status::cancelled : status::expired);
                return;
            }
            // The active transport observes the same deadline and stop token.
            // Wait for its real delivery state before releasing output storage.
            completed.wait(lock, ready);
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
            while (auto job = inbox.receive({clock::time_point::max()})) {
                Ticket* ticket;
                {
                    std::lock_guard lock(mutex);
                    ticket = std::exchange(tickets[job->index], nullptr);
                    if (!ticket) continue;
                    ticket->phase = Ticket::active;
                }
                auto reply = send(job->ctx, ticket->frame);
                {
                    std::lock_guard lock(mutex);
                    *ticket->outcome = std::move(reply);
                    ticket->phase = Ticket::complete;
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
