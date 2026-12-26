#include <axon/task/first_result.hpp>

#include <array>
#include <barrier>
#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
using axon::task::FirstResult;

struct Output {
    std::array<std::uint32_t, 64> words{};
    Output() = default;
    Output(const Output&) = delete;
    const Output* operator&() const = delete;
};

template<class Arg>
concept Publishable = requires(FirstResult<Output>& slot, Arg&& value) {
    { slot.try_publish(std::forward<Arg>(value)) } noexcept -> std::same_as<bool>;
};
static_assert(Publishable<Output&> && Publishable<const Output&>);
static_assert(!Publishable<Output> && !Publishable<const Output>);
static_assert(!std::is_copy_constructible_v<FirstResult<Output>>);
static_assert(requires(const FirstResult<Output>& slot) {
    { slot.get() } noexcept -> std::same_as<const Output*>;
});

void check(bool ok) {
    if (!ok) throw std::runtime_error("FirstResult invariant failed");
}

void sequential() {
    const Output first, other;
    FirstResult<Output> slot;
    check(!slot.get() && slot.try_publish(first));
    check(!slot.try_publish(first) && !slot.try_publish(other));
    check(slot.get() == std::addressof(first));
}

void concurrent() {
    constexpr unsigned writers = 4, readers = 2, rounds = 64;
    std::array<std::array<Output, writers>, rounds> values;
    std::array<FirstResult<Output>, rounds> slots;
    std::array<std::array<bool, writers>, rounds> won{};
    std::barrier start(writers + readers);
    std::array<std::jthread, writers + readers> threads;
    // Equal payloads on even rounds, distinct payloads on odd rounds.
    auto word = [](unsigned round, unsigned writer, unsigned index) {
        return 1 + 10000 * round + (round % 2 ? 100 * writer : 0) + index;
    };
    for (unsigned id = 0; id < threads.size(); ++id) {
        threads[id] = std::jthread([&, id] {
            for (unsigned r = 0; r < rounds; ++r) {
                // Initialize after the barrier so only publication establishes
                // visibility of the payload for the concurrent readers.
                start.arrive_and_wait();
                if (id < writers) {
                    auto& value = values[r][id];
                    for (unsigned i = 0; i < value.words.size(); ++i)
                        value.words[i] = word(r, id, i);
                    won[r][id] = slots[r].try_publish(value);
                } else {
                    const Output* result;
                    while (!(result = slots[r].get())) std::this_thread::yield();
                    unsigned winner = 0;
                    while (winner < writers && result != std::addressof(values[r][winner])) ++winner;
                    check(winner < writers);
                    for (unsigned i = 0; i < result->words.size(); ++i)
                        check(result->words[i] == word(r, winner, i));
                }
            }
        });
    }
    for (auto& thread : threads) thread.join();
    for (unsigned r = 0; r < rounds; ++r) {
        unsigned count = 0;
        for (unsigned w = 0; w < writers; ++w) {
            count += won[r][w];
            check(won[r][w] == (slots[r].get() == std::addressof(values[r][w])));
        }
        check(count == 1);
    }
}
}  // namespace

int main() {
    sequential();
    concurrent();
}
