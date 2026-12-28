#include <axon/fabric_resident.hpp>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace axon::fabric {
namespace {
using std::size_t;
using std::uint64_t;
using Bytes = std::span<const std::byte>;

void validate(ObjectSpec spec, Bytes data, bool has_device) {
    if (!spec.id || !spec.version || !spec.rows || !spec.cols ||
        (spec.precision != 32 && spec.precision != 64) || !data.data())
        throw std::invalid_argument("invalid fabric object");
    if (spec.device && !has_device) throw std::invalid_argument("device residency unavailable");
    const size_t width = spec.precision / 8;
    if (spec.rows > PTRDIFF_MAX / spec.cols / width ||
        spec.rows * spec.cols * width != data.size())
        throw std::invalid_argument("invalid fabric extent");
}

// Charge before allocating and destroy the transport copy before releasing.
struct Staging {
    memory::Reservation registered, cpu, physical;
    std::vector<std::byte> data;
    Staging(const memory::MemoryBudget& cap, const hetero::ResidencyBudget& budget, Bytes src)
        : registered(cap.reserve(src.size())), cpu(budget.cpu.reserve(src.size())),
          physical(budget.physical.reserve(src.size())), data(src.begin(), src.end()) {}
};
} // namespace

uint64_t payload_checksum(Bytes bytes) noexcept {
    // FNV-1a, matching AXON's profile checksum on a binary string.
    uint64_t value = 14695981039346656037ULL;
    for (auto b : bytes) value = (value ^ std::to_integer<unsigned char>(b)) * 1099511628211ULL;
    return value;
}

struct ResidentStore::Record {
    std::mutex mutex;
    ObjectSpec spec;
    hetero::Resident resident;
    ObjectKey key;
    Record(ObjectSpec s, Bytes data, const std::shared_ptr<detail::CudaEngine>& engine,
           const std::shared_ptr<hetero::ResidencyBudget>& budget)
        : spec(s), resident(s.rows, s.cols, s.precision, data, s.device ? engine : nullptr, {}, budget),
          key{s.id, resident.key().id, s.version, s.checksum} {}

    auto access(ObjectKey expected, bool writing = false) {
        std::unique_lock guard(mutex);
        if (!key.id || key != expected) throw std::logic_error("stale fabric object");
        if (writing) {
            if (spec.immutable) throw std::logic_error("immutable fabric shard");
            if (key.version == UINT64_MAX) throw std::overflow_error("fabric versions exhausted");
        }
        return guard;
    }

    ObjectKey publish(hetero::ResidentKey current) {
        auto reader = resident.read(current);
        auto sum = payload_checksum({static_cast<const std::byte*>(reader.host()), resident.info().bytes});
        reader.finish();
        key.checksum = spec.checksum = sum;
        key.version = ++spec.version;
        return key;
    }
};

struct ResidentStore::Job {
    ObjectSpec spec;
    std::unique_ptr<Staging> staging;
    std::mutex mutex;
    std::condition_variable completed;
    bool cancelled{}, done{};
    ObjectKey result;
    std::exception_ptr failure;
};

struct ResidentStore::State {
    StoreLimits limits;
    std::shared_ptr<detail::CudaEngine> engine;
    std::shared_ptr<hetero::ResidencyBudget> budget;
    memory::MemoryBudget registration;
    std::mutex mutex, preparing;
    // Null records reserve IDs and object capacity until checksum and DMA complete.
    std::map<uint64_t, std::shared_ptr<Record>> objects;
    std::array<std::shared_ptr<Job>, 2> slots;
    size_t head{}, count{};
    std::condition_variable ready;
    bool stopping{};
    std::thread worker;

    State(StoreLimits l, std::shared_ptr<detail::CudaEngine> gpu)
        : limits(l), engine(std::move(gpu)), budget(std::make_shared<hetero::ResidencyBudget>(l.memory)),
          registration(l.registration_bytes) {}

    ~State() {
        {
            std::lock_guard guard(mutex);
            stopping = true;
            for (auto& job : slots) if (job) {
                std::lock_guard lock(job->mutex);
                job->cancelled = true;
            }
        }
        ready.notify_one();
        if (worker.joinable()) worker.join();
    }

    void claim(uint64_t id) {
        if (objects.contains(id)) throw std::logic_error("fabric object ID already occupied");
        if (objects.size() >= limits.max_objects) throw std::length_error("fabric object limit");
        objects.emplace(id, nullptr);
    }

    std::shared_ptr<Record> find(uint64_t id) {
        std::lock_guard guard(mutex);
        auto it = objects.find(id);
        if (it == objects.end() || !it->second) throw std::logic_error("fabric object unavailable");
        return it->second;
    }

    std::shared_ptr<Record> prepare(ObjectSpec spec, Bytes data) {
        if (payload_checksum(data) != spec.checksum)
            throw std::invalid_argument("fabric object checksum mismatch");
        std::lock_guard guard(preparing);
        return std::make_shared<Record>(spec, data, engine, budget);
    }

    void pump() {
        std::unique_lock guard(mutex);
        for (;;) {
            ready.wait(guard, [&] { return stopping || count; });
            if (!count) return;
            auto job = slots[head];
            guard.unlock();
            std::shared_ptr<Record> object;
            std::exception_ptr failure;
            try {
                bool skip;
                {
                    std::lock_guard lock(job->mutex);
                    skip = job->cancelled;
                }
                if (!skip) object = prepare(job->spec, job->staging->data);
            } catch (...) { failure = std::current_exception(); }
            job->staging.reset();
            guard.lock();
            {
                std::lock_guard lock(job->mutex);
                auto it = objects.find(job->spec.id);
                if (job->cancelled || failure) {
                    object.reset();
                    objects.erase(it);
                    job->failure = failure;
                } else {
                    job->result = object->key;
                    it->second = std::move(object);
                }
                slots[head].reset();
                head = (head + 1) % slots.size();
                --count;
                job->done = true;
            }
            job->completed.notify_all();
        }
    }
};

ResidentStore::ResidentStore(StoreLimits limits, std::shared_ptr<detail::CudaEngine> gpu)
    : state_(std::make_unique<State>(limits, std::move(gpu))) {}
ResidentStore::~ResidentStore() = default;

ObjectKey ResidentStore::put(ObjectSpec spec, Bytes data) {
    auto& s = *state_;
    validate(spec, data, bool(s.engine));
    {
        std::lock_guard lock(s.mutex);
        s.claim(spec.id);
    }
    try {
        auto object = s.prepare(spec, data);
        const auto key = object->key;
        std::lock_guard guard(s.mutex);
        s.objects.at(spec.id) = std::move(object);
        return key;
    } catch (...) {
        std::lock_guard guard(s.mutex);
        s.objects.erase(spec.id);
        throw;
    }
}

ResidentStore::Upload ResidentStore::submit(ObjectSpec spec, Bytes data) {
    auto& s = *state_;
    validate(spec, data, bool(s.engine));
    std::lock_guard guard(s.mutex);
    if (s.count == s.slots.size()) throw std::length_error("fabric upload slots busy");
    s.claim(spec.id);
    try {
        auto job = std::make_shared<Job>();
        job->spec = spec;
        job->staging = std::make_unique<Staging>(s.registration, *s.budget, data);
        if (!s.worker.joinable()) s.worker = std::thread([&s] { s.pump(); });
        s.slots[(s.head + s.count) % s.slots.size()] = job;
        ++s.count;
        s.ready.notify_one();
        return Upload(std::move(job));
    } catch (...) {
        s.objects.erase(spec.id);
        throw;
    }
}

ResidentStore::Upload::Upload(std::shared_ptr<Job> job) : job_(std::move(job)) {}
bool ResidentStore::Upload::cancel() const {
    if (!job_) return false;
    std::lock_guard lock(job_->mutex);
    if (job_->done || job_->cancelled) return false;
    job_->cancelled = true;
    return true;
}
bool ResidentStore::Upload::done() const {
    if (!job_) throw std::logic_error("inactive fabric upload");
    std::lock_guard lock(job_->mutex);
    return job_->done;
}
ObjectKey ResidentStore::Upload::wait() const {
    if (!job_) throw std::logic_error("inactive fabric upload");
    std::unique_lock lock(job_->mutex);
    job_->completed.wait(lock, [&] { return job_->done; });
    if (job_->failure) std::rethrow_exception(job_->failure);
    if (job_->cancelled) throw std::runtime_error("fabric upload cancelled");
    return job_->result;
}

hetero::Resident::Read ResidentStore::read(ObjectKey key) const {
    auto r = state_->find(key.id);
    auto guard = r->access(key);
    return r->resident.read();
}
ObjectInfo ResidentStore::info(ObjectKey key) const {
    auto r = state_->find(key.id);
    auto guard = r->access(key);
    return {r->spec, r->key, r->resident.info(), r->resident.stats()};
}
StoreStats ResidentStore::stats() const {
    auto& s = *state_;
    std::lock_guard guard(s.mutex);
    auto& b = *s.budget;
    size_t live{};
    for (auto& [id, r] : s.objects) if (r) ++live;
    return {live, s.count, b.cpu.stats(), b.device.stats(), b.pinned.stats(),
            b.physical.stats(), s.registration.stats()};
}
ObjectKey ResidentStore::update(ObjectKey key, size_t offset, Bytes patch, uint64_t checksum) {
    auto r = state_->find(key.id);
    auto guard = r->access(key, true);
    if (patch.empty() || payload_checksum(patch) != checksum)
        throw std::invalid_argument("fabric patch checksum mismatch");
    return r->publish(r->resident.update(r->resident.key(), offset, patch));
}
ResidentStore::DeviceUpdate ResidentStore::write_device(ObjectKey key, size_t offset,
                                                        size_t bytes, bool bulk) {
    auto r = state_->find(key.id);
    auto guard = r->access(key, true);
    return DeviceUpdate(r, r->resident.write_device(r->resident.key(), offset, bytes, bulk));
}
ResidentStore::DeviceUpdate::DeviceUpdate(std::shared_ptr<Record> r,
                                          hetero::Resident::DeviceWrite write)
    : record_(std::move(r)), write_(std::move(write)) {}
void* ResidentStore::DeviceUpdate::data() const { return write_.data(); }
ObjectKey ResidentStore::DeviceUpdate::commit() {
    auto r = std::move(record_);
    if (!r) throw std::logic_error("inactive fabric writer");
    std::lock_guard guard(r->mutex);
    return r->publish(write_.commit());
}
void ResidentStore::release(ObjectKey key) {
    auto r = state_->find(key.id);
    auto guard = r->access(key);
    r->resident.release(r->resident.key());
    r->key = {};
    std::lock_guard lock(state_->mutex);
    state_->objects.erase(key.id);
}

namespace {
struct Result {
    memory::Reservation reservation;
    std::vector<std::byte> bytes;
    Result(const memory::MemoryBudget& budget, Bytes data)
        : reservation(budget.reserve(data.size())), bytes(data.begin(), data.end()) {}
};
void check_id(RequestId key) {
    if (!key.id || !key.lease) throw std::invalid_argument("invalid fabric request ID or lease");
}
} // namespace

struct RequestJournal::State {
    std::mutex mutex;
    const size_t capacity;
    memory::MemoryBudget budget;
    uint64_t lease{}, retired{}, high{};
    std::map<uint64_t, JournalEntry> records;

    State(size_t entries, size_t bytes) : capacity(entries), budget(bytes) {
        if (!entries) throw std::invalid_argument("empty fabric journal");
    }

    JournalEntry& current(RequestId key) {
        check_id(key);
        auto it = records.find(key.id);
        if (key.lease != lease || it == records.end()) throw std::logic_error("unknown fabric request");
        return it->second;
    }
};

RequestJournal::RequestJournal(size_t entries, size_t bytes)
    : state_(std::make_unique<State>(entries, bytes)) {}
RequestJournal::~RequestJournal() = default;

JournalEntry RequestJournal::begin(RequestId key, uint64_t fingerprint) {
    check_id(key);
    auto& s = *state_;
    std::lock_guard lock(s.mutex);
    if (key.lease <= s.retired || (s.lease && key.lease != s.lease))
        throw std::logic_error("inactive fabric lease");
    if (auto it = s.records.find(key.id); it != s.records.end()) {
        if (it->second.fingerprint != fingerprint) throw std::logic_error("request ID collision");
        return it->second;
    }
    if (key.id <= s.high) throw std::logic_error("retired fabric request ID");
    if (s.records.size() == s.capacity) {
        auto acked = std::ranges::find_if(s.records, [](const auto& pair) {
            return pair.second.state == RequestState::acknowledged;
        });
        if (acked == s.records.end()) throw std::length_error("fabric journal full");
        s.records.erase(acked);
    }
    JournalEntry entry{RequestState::submitted, {}, fingerprint};
    s.records.emplace(key.id, entry);
    s.lease = key.lease;
    s.high = key.id;
    entry.state = RequestState::accepted;
    return entry;
}

JournalEntry RequestJournal::lookup(RequestId key) const {
    check_id(key);
    auto& s = *state_;
    std::lock_guard lock(s.mutex);
    if (key.lease <= s.retired) return {RequestState::retired, {}, 0};
    if (s.lease && key.lease != s.lease) throw std::logic_error("inactive fabric lease");
    if (auto it = s.records.find(key.id); it != s.records.end()) return it->second;
    return {key.id <= s.high ? RequestState::retired : RequestState::missing, {}, 0};
}

JournalEntry RequestJournal::complete(RequestId key, Bytes result) {
    auto& s = *state_;
    std::lock_guard lock(s.mutex);
    auto& entry = s.current(key);
    if (entry.state == RequestState::completed && std::ranges::equal(*entry.result, result))
        return entry;
    if (entry.state != RequestState::submitted) throw std::logic_error("fabric request already terminal");
    auto saved = std::make_shared<Result>(s.budget, result);
    entry.result = std::shared_ptr<const std::vector<std::byte>>(saved, &saved->bytes);
    entry.state = RequestState::completed;
    return entry;
}
JournalEntry RequestJournal::fail(RequestId key) {
    auto& s = *state_;
    std::lock_guard lock(s.mutex);
    auto& entry = s.current(key);
    if (entry.state != RequestState::submitted && entry.state != RequestState::failed)
        throw std::logic_error("fabric request already terminal");
    entry.state = RequestState::failed;
    return entry;
}
JournalEntry RequestJournal::ack(RequestId key) {
    auto& s = *state_;
    std::lock_guard lock(s.mutex);
    auto& entry = s.current(key);
    if (entry.state == RequestState::submitted) throw std::logic_error("fabric request still running");
    entry.state = RequestState::acknowledged;
    entry.result.reset();
    return entry;
}
void RequestJournal::retire(uint64_t lease) {
    auto& s = *state_;
    std::lock_guard lock(s.mutex);
    if (!lease || s.lease != lease) throw std::logic_error("inactive fabric lease");
    for (auto& [id, entry] : s.records)
        if (entry.state == RequestState::submitted) throw std::logic_error("fabric requests still running");
    s.records.clear();
    s.retired = lease;
    s.lease = s.high = 0;
}
memory::BudgetStats RequestJournal::result_budget() const { return state_->budget.stats(); }

} // namespace axon::fabric
