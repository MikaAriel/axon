#include <axon/task.hpp>

#include <chrono>
#include <memory>
#include <stdexcept>

namespace {
using axon::status;
using namespace std::chrono_literals;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void wrap(std::size_t capacity) {
    // Keep the ring full between receives. This catches overwriting a live
    // element or advancing the tail when an enqueue was rejected.
    axon::task::channel<std::unique_ptr<std::size_t>> queue(capacity, capacity);
    const axon::context ctx{axon::clock::now() + 5s};
    for (std::size_t i = 0; i < capacity; ++i)
        queue.try_send(std::make_unique<std::size_t>(i), 1).value();
    const auto count = 10 * capacity + 1;
    for (std::size_t i = 0; i < count; ++i) {
        auto next = std::make_unique<std::size_t>(i + capacity);
        check(queue.try_send(std::move(next), 0) == std::unexpected(status::busy) && next,
              "full ring took ownership");
        check(*queue.receive(ctx).value() == i, "FIFO order changed across wrap");
        queue.try_send(std::move(next), 1).value();
    }
    queue.close();
    for (std::size_t i = 0; i < capacity; ++i)
        check(*queue.receive(ctx).value() == count + i, "closed ring lost a message");
    check(queue.receive(ctx) == std::unexpected(status::closed), "closed ring did not drain");
}
}  // namespace

int main() {
    for (auto capacity : {1U, 2U, 7U, 32U}) wrap(capacity);
}
