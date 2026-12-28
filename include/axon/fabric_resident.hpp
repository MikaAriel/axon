#pragma once
#include <axon/residency.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace axon::fabric {

// Fast corruption check over the exact packed wire representation. Peer
// authentication and authorization belong to the enclosing transport.
[[nodiscard]] std::uint64_t payload_checksum(std::span<const std::byte> bytes) noexcept;

struct ObjectSpec {
    std::uint64_t id{}, version{};
    std::size_t rows{}, cols{};
    unsigned precision{}; // packed row-major FP32 or FP64
    bool immutable{true}, device{};
    std::uint64_t checksum{};
};
struct ObjectKey {
    std::uint64_t id{}, generation{}, version{}, checksum{};
    bool operator==(const ObjectKey&) const = default;
};
struct StoreLimits {
    hetero::MemoryLimits memory{256u<<20, 256u<<20, 256u<<20, 512u<<20};
    std::size_t registration_bytes{64u<<20}; // aggregate transport staging
    std::size_t max_objects{256};
};
struct StoreStats {
    std::size_t objects{}, uploads{};
    memory::BudgetStats cpu, device, pinned, physical, registration;
};
struct ObjectInfo {
    ObjectSpec spec;
    ObjectKey key;
    hetero::ResidentInfo resident;
    hetero::ResidencyStats traffic;
};

// Worker-local namespace. The authenticated worker binds a store to its
// session. A lease can be moved to the thread that fences submitted work.
class ResidentStore {
    struct State;
    struct Job;
    struct Record;
    std::unique_ptr<State> state_;
public:
    class Upload {
        friend class ResidentStore;
        std::shared_ptr<Job> job_;
        explicit Upload(std::shared_ptr<Job>);
    public:
        // Cancellation wins only before publication. wait() reports failure
        // or cancellation after staging and any in-flight DMA have drained.
        bool cancel() const;
        [[nodiscard]] bool done() const;
        [[nodiscard]] ObjectKey wait() const;
    };
    class DeviceUpdate {
        friend class ResidentStore;
        std::shared_ptr<Record> record_;
        hetero::Resident::DeviceWrite write_;
        DeviceUpdate(std::shared_ptr<Record>, hetero::Resident::DeviceWrite);
    public:
        DeviceUpdate(DeviceUpdate&&) noexcept = default;
        [[nodiscard]] void* data() const;
        // Fence first, refresh the changed host range and checksum, then publish.
        [[nodiscard]] ObjectKey commit();
    };

    explicit ResidentStore(StoreLimits limits = {}, std::shared_ptr<detail::CudaEngine> gpu = {});
    ~ResidentStore();
    ResidentStore(const ResidentStore&) = delete;
    ResidentStore& operator=(const ResidentStore&) = delete;
    [[nodiscard]] ObjectKey put(ObjectSpec, std::span<const std::byte> data);
    // Two FIFO slots including the upload in progress. Source is copied before
    // returning. No transport or caller pointer is retained by the worker.
    [[nodiscard]] Upload submit(ObjectSpec, std::span<const std::byte> data);
    [[nodiscard]] hetero::Resident::Read read(ObjectKey) const;
    [[nodiscard]] ObjectInfo info(ObjectKey) const;
    [[nodiscard]] StoreStats stats() const;
    [[nodiscard]] ObjectKey update(ObjectKey, std::size_t byte_offset,
                                   std::span<const std::byte> patch, std::uint64_t patch_checksum);
    [[nodiscard]] DeviceUpdate write_device(ObjectKey, std::size_t byte_offset,
                                            std::size_t bytes, bool bulk = false);
    void release(ObjectKey);
};

struct RequestId {
    std::uint64_t id{}, lease{};
    bool operator==(const RequestId&) const = default;
};
enum class RequestState { missing, accepted, submitted, completed, failed, acknowledged, retired };
struct JournalEntry {
    RequestState state{};
    std::shared_ptr<const std::vector<std::byte>> result;
    std::uint64_t fingerprint{};
};

// One live lease per journal. Request numbers increase within a lease. Only
// begin() returning accepted grants permission to submit. An ACK can release
// the bytes while a consumer still holds a result, which stays charged.
class RequestJournal {
    struct State;
    std::unique_ptr<State> state_;
public:
    RequestJournal(std::size_t max_entries, std::size_t max_result_bytes);
    ~RequestJournal();
    RequestJournal(const RequestJournal&) = delete;
    RequestJournal& operator=(const RequestJournal&) = delete;
    [[nodiscard]] JournalEntry begin(RequestId, std::uint64_t fingerprint);
    [[nodiscard]] JournalEntry lookup(RequestId) const;
    JournalEntry complete(RequestId, std::span<const std::byte> result);
    JournalEntry fail(RequestId);
    JournalEntry ack(RequestId);
    // Terminal entries may be discarded when a session is explicitly closed.
    // A new lease must be greater than every retired one.
    void retire(std::uint64_t lease);
    [[nodiscard]] memory::BudgetStats result_budget() const;
};

} // namespace axon::fabric
