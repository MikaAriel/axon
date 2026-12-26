#include <axon/resources.hpp>
#include <algorithm>
#include <mutex>
#include <map>
#include <stdexcept>
#include <vector>

namespace axon {
struct RuntimeResources::State {
    explicit State(std::shared_ptr<memory::MemoryBudget> b) : budget(std::move(b)) {}
    std::shared_ptr<memory::MemoryBudget> budget;
    std::mutex mutex;
    std::vector<int> assigned;
    std::map<int, std::weak_ptr<memory::MemoryBudget>> regions;
};

std::shared_ptr<memory::MemoryBudget> RuntimeResources::region(int device, std::size_t limit) const {
    std::lock_guard guard(state_->mutex);
    auto& weak = state_->regions[device];
    if (auto current = weak.lock()) {
        if (current->stats().limit_bytes != limit)
            throw std::invalid_argument("inconsistent shared array region limit");
        return current;
    }
    auto created = std::make_shared<memory::MemoryBudget>(limit);
    weak = created;
    return created;
}

RuntimeResources::RuntimeResources(std::shared_ptr<memory::MemoryBudget> memory)
    : state_(std::make_shared<State>(std::move(memory))) {
    if (!state_->budget) throw std::invalid_argument("runtime resources require a memory budget");
}

std::shared_ptr<memory::MemoryBudget> RuntimeResources::budget() const noexcept {
    return state_->budget;
}

std::shared_ptr<void> RuntimeResources::claim(std::span<const int> cpus, std::size_t quota) const {
    struct Lease {
        std::shared_ptr<State> state;
        std::vector<int> cpus;
        ~Lease() {
            if (!state) return;
            std::lock_guard guard(state->mutex);
            for (int id : cpus) std::erase(state->assigned, id);
        }
    };
    auto lease = std::make_shared<Lease>();
    lease->cpus.assign(cpus.begin(), cpus.end());
    std::lock_guard guard(state_->mutex);
    auto& used = state_->assigned;
    for (int cpu : cpus)
        if (std::ranges::find(used, cpu) != used.end())
            throw std::invalid_argument("CPU already reserved by another runtime");
    if (quota && used.size() + cpus.size() > quota)
        throw std::invalid_argument("shared CPU reservations exceed cgroup worker limit");
    used.insert(used.end(), cpus.begin(), cpus.end());
    lease->state = state_;
    return lease;
}
} // namespace axon
