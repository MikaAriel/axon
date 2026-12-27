#include <axon/net/shm_slots.hpp>
#include "../src/net/slot_window.hpp"

#include <array>
#include <cerrno>
#include <future>
#include <latch>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace axon::bulk;
using axon::status;
using namespace std::chrono_literals;

void check(bool value, std::source_location line = std::source_location::current()) {
    if (!value) throw std::runtime_error("slot test line " + std::to_string(line.line()));
}
axon::context ctx() { return {axon::clock::now() + 3s}; }
std::array<int,2> sockets() {
    std::array<int,2> pair{};
    check(::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair.data()) == 0);
    return pair;
}
SlotOptions options(std::size_t slots = 1, std::size_t limit = 32768) {
    return {slots, 1024, std::make_shared<axon::memory::MemoryBudget>(limit)};
}
auto reader(int fd, SlotOptions config) {
    return std::async(std::launch::async, [=] {
        return std::make_unique<TrustedSlots>(fd, SlotRole::consumer, config, ctx());
    });
}
void fill(std::span<std::byte> dst) {
    for (auto& b : dst) b = std::byte{11};
}
std::uint64_t inspect(axon::context, Bytes bytes) {
    for (auto b : bytes) check(b == std::byte{11});
    return bytes.size();
}

void sequence_boundary() {
    using axon::bulk::detail::SlotWindow;
    constexpr auto wrap = std::uint64_t{1} << 32;
    constexpr auto last = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t slots : {1, 3, 32}) {
        // Prime every slot, fill the window across a zero marker and drain it.
        SlotWindow sender{wrap - slots - 1, wrap - slots - 1}, reader = sender;
        std::array<std::uint32_t, 32> marks{};
        std::array<Loan, 32> pending{};
        for (int round = 0; round < 4; ++round) {
            for (std::size_t i = 0; i < slots; ++i) {
                const auto loan = sender.issue(7, slots, 64);
                check(!sender.full(slots) && loan.sequence == sender.next);
                check(marks[loan.slot] != sender.marker());
                marks[loan.slot] = sender.marker();
                pending[i] = loan;
                ++sender.next;
            }
            check(sender.full(slots));
            for (std::size_t i = 0; i < slots; ++i) {
                const auto loan = pending[i];
                check(reader.matches(loan, 7, slots, 64) && reader.marker() == marks[loan.slot]);
                check((reader.marker() == 0) == (loan.sequence == wrap));
                auto stale = loan;
                stale.sequence ^= wrap;  // Same low word, different DATA/ACK.
                check(!reader.matches(stale, 7, slots, 64));
                check(!sender.matches_ack(stale, 7, slots, 64));
                check(sender.matches_ack(loan, 7, slots, 64));
                ++reader.next;
                ++sender.oldest;
            }
            check(sender.idle());
        }
    }
    SlotWindow end{last - 1, last - 1};
    const auto loan = end.issue(7, 3, 64);
    check(!end.exhausted() && end.matches(loan, 7, 3, 64));
    ++end.next;
    check(end.exhausted() && !end.idle() && end.matches_ack(loan, 7, 3, 64));
    ++end.oldest;
    check(end.idle() && end.exhausted() && !end.matches(loan, 7, 3, 64));
}

void two_processes() {
    auto pair = sockets();
    auto pid = ::fork();
    check(pid >= 0);
    if (!pid) {
        ::close(pair[0]);
        try {
            TrustedSlots receiver(pair[1], SlotRole::consumer, options(2), ctx());
            for (unsigned n = 1; n <= 8; ++n) {
                auto seen = receiver.consume(ctx(), [](axon::context ctx, Bytes bytes) {
                    const auto page = ::sysconf(_SC_PAGESIZE);
                    check(page > 0);
                    const auto address = reinterpret_cast<std::uintptr_t>(bytes.data());
                    void* base = reinterpret_cast<void*>(address - address % page);
                    check(::mprotect(base, page, PROT_READ | PROT_WRITE) == -1 && errno == EACCES);
                    return inspect(ctx, bytes);
                });
                check(seen && seen->loan.sequence == n && seen->reply == n * 100);
            }
            ::_exit(0);
        } catch (...) { ::_exit(1); }
    }
    ::close(pair[1]);
    auto cfg = options(2);
    {
        TrustedSlots sender(pair[0], SlotRole::producer, cfg, ctx());
        check(cfg.shm_budget->stats().reserved_bytes >= 2048);
        for (unsigned i = 1; i <= 8; i += 2) {
            auto a = sender.publish(ctx(), i * 100, fill).value();
            auto b = sender.publish(ctx(), (i + 1) * 100, fill).value();
            check(a.slot != b.slot && a.generation && a.generation == b.generation);
            bool entered = false;
            auto full = sender.publish(ctx(), 1, [&](auto) { entered = true; });
            check(!full && full.error().reason == status::busy && !entered);
            for (auto loan : {a, b}) {
                auto response = sender.acknowledge(ctx()).value();
                check(loan == response.loan && loan.bytes == response.reply);
            }
        }
        check(!sender.quarantined());
    }
    check(!cfg.shm_budget->stats().reserved_bytes);
    int code{};
    check(::waitpid(pid, &code, 0) == pid && WIFEXITED(code) && !WEXITSTATUS(code));
}

void timeout_isolates_reader() {
    auto pair = sockets();
    auto consumer = reader(pair[1], options());
    TrustedSlots sender(pair[0], SlotRole::producer, options(), ctx());
    auto receiver = consumer.get();
    auto failed = sender.publish(ctx(), 16, [](auto) { throw std::runtime_error("producer"); });
    check(!failed && failed.error().sent == axon::delivery::not_sent && !sender.quarantined());
    auto original = sender.publish(ctx(), 16, fill).value();
    std::latch entered(1), finish(1);
    auto pending = std::async(std::launch::async, [&] {
        return receiver->consume(ctx(), [&](axon::context c, Bytes input) {
            entered.count_down();
            finish.wait();
            return inspect(c, input);
        });
    });
    entered.wait();
    auto lost = sender.acknowledge({axon::clock::now() + 5ms});
    check(!lost && lost.error().sent == axon::delivery::uncertain &&
          lost.error().reason == status::expired && sender.quarantined());
    bool reused = false;
    auto unavailable = sender.publish(ctx(), 16, [&](auto) { reused = true; });
    check(!unavailable && unavailable.error().reason == status::closed && !reused);

    // Keep the old reader active while a new socket negotiates a disjoint mapping.
    auto fresh = sockets();
    auto next = reader(fresh[1], options());
    TrustedSlots replacement(fresh[0], SlotRole::producer, options(), ctx());
    auto new_receiver = next.get();
    auto loan = replacement.publish(ctx(), 16, [](auto dst) { dst.front() = std::byte{55}; }).value();
    check(loan.generation != original.generation);
    check(new_receiver->consume(ctx(), [](auto, Bytes b) { return std::to_integer<int>(b.front()); })
              .value().reply == 55);
    check(replacement.acknowledge(ctx()).value().loan == loan);
    finish.count_down();
    check(!pending.get() && receiver->quarantined());
}

void reject_mismatch() {
    for (bool budget : {false, true}) {
        auto pair = sockets();
        auto cfg = budget ? options(1, 1024) : options(2);
        auto consumer = reader(pair[1], cfg);
        bool refused = false;
        try { TrustedSlots sender(pair[0], SlotRole::producer, options(), ctx()); }
        catch (const std::runtime_error&) { refused = true; }
        check(refused);
        refused = false;
        try { (void)consumer.get(); }
        catch (const std::bad_alloc&) { refused = budget; }
        catch (const std::runtime_error&) { refused = !budget; }
        check(refused && !cfg.shm_budget->stats().reserved_bytes);
    }
}

void missing_reply() {
    for (bool invalid : {false, true}) {
        auto pair = sockets();
        const int inject = ::dup(pair[1]);
        check(inject >= 0);
        auto consumer = reader(pair[1], options());
        TrustedSlots sender(pair[0], SlotRole::producer, options(), ctx());
        auto receiver = consumer.get();
        const auto loan = sender.publish(ctx(), 16, fill).value();
        if (invalid) {
            // Malformed ACK with the right slot but a stale generation.
            const std::array<std::uint64_t,7> packet{0x41584f4e53484d01ULL,4,
                loan.generation - 1,loan.slot,loan.sequence,loan.bytes,0};
            check(::send(inject, packet.data(), sizeof(packet), MSG_NOSIGNAL) == sizeof(packet));
        } else {
            auto failed = receiver->consume(ctx(), [](auto, Bytes) -> std::uint64_t {
                throw std::runtime_error("consumer failed");
            });
            check(!failed && receiver->quarantined());
        }
        ::close(inject);
        auto reply = sender.acknowledge(ctx());
        check(!reply && reply.error().sent == axon::delivery::uncertain && sender.quarantined());
    }
}

void abrupt_exit() {
    auto pair = sockets();
    const auto pid = ::fork();
    check(pid >= 0);
    if (!pid) {
        ::close(pair[0]);
        TrustedSlots receiver(pair[1], SlotRole::consumer, options(), ctx());
        (void)receiver.consume(ctx(), [](auto, Bytes) -> std::uint64_t { ::_exit(7); });
        ::_exit(1);
    }
    ::close(pair[1]);
    TrustedSlots sender(pair[0], SlotRole::producer, options(), ctx());
    check(sender.publish(ctx(), 16, fill).has_value());
    check(!sender.acknowledge(ctx()) && sender.quarantined());
    int code{};
    check(::waitpid(pid, &code, 0) == pid && WIFEXITED(code) && WEXITSTATUS(code) == 7);
}
}

int main() {
    sequence_boundary();
    two_processes();
    abrupt_exit();
    timeout_isolates_reader();
    reject_mismatch();
    missing_reply();
}
