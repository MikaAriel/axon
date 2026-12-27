#include <axon/task/slot_worker.hpp>

int main() {
    axon::task::SlotWorker<int, int> worker({}, [](auto&, int i, auto) { return i; });
    return worker.reserved_bytes() == 0;
}
