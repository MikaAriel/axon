#include <axon/net/slot_hub.hpp>
#include <axon/memory/pool.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <future>
#include <iostream>
#include <latch>
#include <semaphore>
#include <source_location>
#include <stdexcept>
#include <string_view>
#include <sys/socket.h>

namespace {
using namespace axon;
using namespace axon::bulk;
using namespace std::chrono_literals;
using Endpoint = std::unique_ptr<TrustedSlots>;
using Budget = memory::MemoryBudget;
void check(bool ok, std::source_location at = std::source_location::current()) {
    if (!ok) throw std::runtime_error("slot hub line " + std::to_string(at.line()));
}
context ctx() { return {axon::clock::now() + 5s}; }
struct Connections {
    std::shared_ptr<Budget> shm = std::make_shared<Budget>(128U << 20);
    std::vector<Endpoint> senders, receivers;
    explicit Connections(unsigned n, std::size_t bytes = 1024, std::size_t slots = 1) {
        SlotOptions options{slots, bytes, shm};
        for (unsigned i = 0; i < n; ++i) {
            int sockets[2];
            check(::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sockets) == 0);
            auto next = std::async(std::launch::async, [fd = sockets[1], options] {
                return std::make_unique<TrustedSlots>(fd, SlotRole::consumer, options, ctx());
            });
            senders.push_back(std::make_unique<TrustedSlots>(sockets[0], SlotRole::producer, options, ctx()));
            receivers.push_back(next.get());
        }
    }
};
auto frame(unsigned value) { return Frame(std::vector<std::byte>(64, std::byte(value))); }
auto inspect(context, Bytes bytes) { return std::to_integer<unsigned>(bytes.front()); }

void independent() {
    Connections endpoints(2);
    auto budget = std::make_shared<Budget>(1U << 20);
    {
        SlotHub hub(std::move(endpoints.senders), 1, budget);
        check(hub.subscribers() == 2);
        auto reserved = budget->stats().reserved_bytes;
        check(reserved > 0);
        std::array<result<LoanReply>, 1> short_results{};
        check(hub.publish(ctx(), frame(1), short_results).error() == status::invalid);
        auto post = [&](unsigned i) {
            return std::async(std::launch::async, [&, i] {
                std::array<result<LoanReply>, 2> replies{};
                hub.publish(ctx(), frame(i), replies).value();
                return replies;
            });
        };
        std::latch blocked(1), release(1);
        auto slow = std::async(std::launch::async, [&] {
            auto& reader = *endpoints.receivers[0];
            check(reader.consume(ctx(), [&](context c, Bytes data) {
                blocked.count_down();
                release.wait();
                return inspect(c, data);
            }).value().reply == 1);
            check(reader.consume(ctx(), inspect).value().reply == 2);
        });
        auto& fast = *endpoints.receivers[1];
        auto first = post(1);
        blocked.wait();
        check(fast.consume(ctx(), inspect).value().reply == 1);
        auto second = post(2);
        check(fast.consume(ctx(), inspect).value().reply == 2);
        auto third = post(3);
        check(fast.consume(ctx(), inspect).value().reply == 3);
        const bool independent = third.wait_for(2s) == std::future_status::ready;
        release.count_down();
        check(independent);
        auto results = third.get();
        check(!results[0] && results[0].error().reason == status::busy &&
              results[0].error().sent == delivery::not_sent && results[1].value().reply == 3);
        for (auto& r : first.get()) check(r.value().reply == 1);
        for (auto& r : second.get()) check(r.value().reply == 2);
        slow.get();
        check(budget->stats().reserved_bytes == reserved);
    }
    check(!budget->stats().reserved_bytes);
    endpoints.receivers.clear();
    check(!endpoints.shm->stats().reserved_bytes);
}

void deadlines() {
    Connections endpoints(1);
    SlotHub hub(std::move(endpoints.senders), 2, std::make_shared<Budget>(32768));
    std::latch blocked(1), release(1);
    auto slow = std::async(std::launch::async, [&] {
        return endpoints.receivers[0]->consume(ctx(), [&](context c, Bytes data) {
            blocked.count_down();
            release.wait();
            return inspect(c, data);
        });
    });
    auto post = [&](context c) {
        std::array<result<LoanReply>, 1> replies{};
        hub.publish(c, frame(1), replies).value();
        return replies.front();
    };
    auto first = std::async(std::launch::async, post, ctx());
    blocked.wait();
    memory::Pool pool{{64, 1, 1}};
    std::array<result<LoanReply>, 1> replies{};
    hub.publish({axon::clock::now() + 10ms}, pool.try_frame(64, [](auto) {}).value(), replies).value();
    auto expired = replies.front();
    check(!pool.stats().in_use_blocks);
    std::stop_source stop;
    stop.request_stop();
    auto cancelled = post({ctx().deadline, stop.get_token()});
    hub.close();
    auto lost = first.get();
    release.count_down();
    check(!slow.get());
    check(!expired && expired.error().reason == status::expired && expired.error().sent == delivery::not_sent);
    check(!cancelled && cancelled.error().reason == status::cancelled);
    check(!lost && lost.error().sent == delivery::uncertain);
    auto closed = post(ctx());
    check(!closed && closed.error().reason == status::closed && closed.error().sent == delivery::not_sent);
}

void recover_queue() {
    Connections endpoints(2);
    SlotHub hub(std::move(endpoints.senders), 1, std::make_shared<Budget>(32768));
    std::latch blocked(1), release(1);
    auto slow = std::async(std::launch::async, [&] {
        auto& reader = *endpoints.receivers[0];
        auto a = reader.consume(ctx(), [&](context c, Bytes input) {
            blocked.count_down();
            release.wait();
            return inspect(c, input);
        });
        auto c = reader.consume(ctx(), inspect);
        check(a.value().reply == 1 && c.value().reply == 4 && c.value().loan.sequence == 2);
    });
    // Target 1 receives after target 0's admission has been attempted. This
    // makes the ordering deterministic even with a heavily loaded scheduler.
    auto post = [&](unsigned id, context c) {
        auto pending = std::async(std::launch::async, [&, id, c] {
            std::array<result<LoanReply>, 2> responses{};
            hub.publish(c, frame(id), responses).value();
            return responses;
        });
        check(endpoints.receivers[1]->consume(ctx(), inspect).value().reply == id);
        return pending;
    };
    auto a = post(1, ctx());
    blocked.wait();
    auto b = post(2, context::for_timeout(100ms)).get();
    std::stop_source stop;
    auto cancelled = post(3, {ctx().deadline, stop.get_token()});
    // Wait for a subsequent ACK on the fast endpoint so cancelling the
    // queued delivery cannot interrupt that endpoint's previous ACK.
    auto barrier = post(5, ctx()).get();
    stop.request_stop();
    auto d = cancelled.get();
    auto c = post(4, ctx());
    release.count_down();
    check(a.get()[0].value().reply == 1);
    check(!b[0] && b[0].error().reason == status::expired &&
          b[0].error().sent == delivery::not_sent);
    check(!d[0] && d[0].error().reason == status::cancelled &&
          d[0].error().sent == delivery::not_sent);
    check(!barrier[0] && barrier[0].error().reason == status::busy &&
          barrier[1].value().reply == 5);
    check(c.get()[0].value().reply == 4);
    slow.get();
}

void recover_bytes() {
    constexpr auto bytes = 1U << 20;
    Connections endpoints(1, bytes);
    SlotHub hub(std::move(endpoints.senders), 1, std::make_shared<Budget>(32768));
    std::latch entered(1), release(1);
    auto reader = std::async(std::launch::async, [&] {
        return endpoints.receivers[0]->consume(ctx(), [&](context c, Bytes input) {
            entered.count_down();
            release.wait();
            return inspect(c, input);
        });
    });
    auto first = std::async(std::launch::async, [&] {
        std::array<result<LoanReply>, 1> result{};
        hub.publish(ctx(), frame(1), result).value();
        return result.front();
    });
    entered.wait();
    // Reuse the same 1 MiB payload. Failure to refund a timed-out queue
    // entry's byte charge would hit the 64 MiB cap while the first ACK waits.
    Frame payload(std::vector<std::byte>(bytes, std::byte{2}));
    unsigned expired{};
    for (unsigned i = 0; i < 72; ++i) {
        std::array<result<LoanReply>, 1> replies{};
        hub.publish(context::for_timeout(1ms), payload, replies).value();
        if (!replies[0] && replies[0].error().reason == status::expired &&
            replies[0].error().sent == delivery::not_sent) ++expired;
    }
    release.count_down();
    check(reader.get().value().reply == 1 && first.get().value().reply == 1);
    check(expired == 72);
}

void limits() {
    auto budget = std::make_shared<Budget>(1U << 20);
    {
        Connections links(2);
        SlotHub hub(std::move(links.senders), 4, budget);
    }
    auto tight = std::make_shared<Budget>(budget->stats().peak_bytes - 1);
    Connections links(2);
    try { SlotHub hub(std::move(links.senders), 4, tight); check(false); }
    catch (const std::bad_alloc&) {}
    check(!tight->stats().reserved_bytes && tight->stats().failures == 1);
    try { SlotHub hub(std::move(links.receivers), 4, budget); check(false); }
    catch (const std::invalid_argument&) {}
}

// Two immutable pooled payloads. At concurrency eight each logical producer
// uses four callers. Timings cover publish through the final ACK, not setup,
// worker scheduling before admission, or the reply checks.
void concurrent(unsigned n, unsigned bytes, unsigned outstanding, unsigned mapping_slots,
                unsigned calls, bool report) {
    Connections links(n, bytes, mapping_slots);
    auto budget = std::make_shared<Budget>(8U << 20);
    memory::Pool pool({{bytes, 2, 2}}, budget);
    std::array<Frame, 2> inputs;
    for (unsigned id = 0; id < 2; ++id)
        inputs[id] = pool.try_frame(bytes, [id](auto dst) { std::ranges::fill(dst, std::byte(id + 1)); }).value();
    SlotHub hub(std::move(links.senders), outstanding, budget);
    const auto managed = budget->stats().reserved_bytes;
    std::vector<std::future<void>> readers, producers;
    for (auto& link : links.receivers) {
        readers.emplace_back(std::async(std::launch::async, [&, endpoint = link.get()] {
            for (unsigned i = 0; i < calls; ++i) {
                auto r = endpoint->consume(ctx(), [&](context c, Bytes data) {
                    check(data.size() == bytes && data.front() == data.back());
                    return inspect(c, data);
                });
                if (!r) break; // Completion counts are checked on the producer.
            }
        }));
    }
    const auto callers = std::max(2u, outstanding);
    std::barrier begin(callers);
    std::counting_semaphore<8> permits(outstanding);
    struct Sample { double us{}; unsigned replied{}, not_sent{}, uncertain{}; };
    std::vector<Sample> samples(calls);
    for (unsigned lane = 0; lane < callers; ++lane) {
        producers.emplace_back(std::async(std::launch::async, [&, lane] {
            const auto source = lane % 2;
            std::vector<result<LoanReply>> replies(n);
            begin.arrive_and_wait();
            for (unsigned i = lane; i < calls; i += callers) {
                permits.acquire();
                const auto start = axon::clock::now();
                hub.publish(ctx(), inputs[source], replies).value();
                auto& sample = samples[i];
                sample.us = std::chrono::duration<double, std::micro>(axon::clock::now() - start).count();
                permits.release();
                for (const auto& r : replies) {
                    if (r) {
                        check(r->reply == source + 1 && r->loan.bytes == bytes);
                        if (replies[0]) check(r->loan.sequence == replies[0]->loan.sequence);
                        ++sample.replied;
                    } else if (r.error().sent == delivery::not_sent) ++sample.not_sent;
                    else ++sample.uncertain;
                }
            }
        }));
    }
    for (auto& producer : producers) producer.get();
    hub.close();
    for (auto& reader : readers) reader.get();
    check(budget->stats().reserved_bytes == managed);
    Sample total;
    for (auto& sample : samples) {
        total.replied += sample.replied;
        total.not_sent += sample.not_sent;
        total.uncertain += sample.uncertain;
    }
    if (report) {
        std::ranges::sort(samples, {}, &Sample::us);
        auto p = [&](unsigned q) { return samples[(calls * q + 99) / 100 - 1].us; };
        std::cout << "2," << n << ',' << bytes << ',' << outstanding << ',' << mapping_slots << ',' << calls << ','
                  << total.replied << ',' << total.not_sent << ',' << total.uncertain << ','
                  << std::uint64_t(total.replied) * bytes << ',' << p(50) << ',' << p(95) << ',' << p(99)
                  << ',' << managed << ',' << links.shm->stats().reserved_bytes << '\n';
    }
    check(total.replied == n * calls);
}
}
int main(int argc, char** argv) {
    if (argc >= 2 && std::string_view(argv[1]) == "--bench") {
        const std::string_view mode = argc == 3 ? argv[2] : "1";
        if (argc > 3 || (mode != "1" && mode != "8" && mode != "sweep")) return 2;
        std::cout << "sources,subscribers,bytes,outstanding,mapping_slots,calls,replied,not_sent,uncertain,"
                     "acked_copy_bytes,p50_us,p95_us,p99_us,managed_bytes,shm_both_sides_bytes\n";
        for (auto n : {1, 2, 4}) for (auto bytes : {1024, 65536, 1048576})
            for (auto outstanding : {1, 8}) {
                if (mode != "8") concurrent(n, bytes, outstanding, 1, 256, true);
                if (mode != "1") concurrent(n, bytes, outstanding, 8, 256, true);
            }
        return 0;
    }
    limits();
    independent();
    deadlines();
    recover_queue();
    recover_bytes();
    concurrent(4, 1024, 8, 1, 64, false);
}
