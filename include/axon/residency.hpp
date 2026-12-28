#pragma once

#include <axon/memory/budget.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace axon::detail { struct CudaEngine; }

namespace axon::hetero {

// Payload limits in bytes. The pinned snapshot is part of cpu_bytes.
// physical_bytes caps CPU + device together, including on shared-memory GPUs.
struct MemoryLimits {
    std::size_t cpu_bytes = SIZE_MAX, device_bytes = SIZE_MAX;
    std::size_t pinned_bytes = SIZE_MAX, physical_bytes = SIZE_MAX;
};

// Optional aggregate limits for a set of residents. Reservations stay charged
// as long as the backing allocations, even if the last lease outlives its owner.
struct ResidencyBudget {
    memory::MemoryBudget cpu, device, pinned, physical;
    explicit ResidencyBudget(MemoryLimits limits)
        : cpu(limits.cpu_bytes), device(limits.device_bytes),
          pinned(limits.pinned_bytes), physical(limits.physical_bytes) {}
};

struct ResidentKey {
    std::uint64_t id{}, generation{}, version{};
    bool operator==(const ResidentKey&) const = default;
};

enum class Location { cpu, mirrored, released, quarantined };
enum class Owner { cpu, device };

struct ResidentInfo {
    ResidentKey key;
    std::size_t rows{}, cols{}, bytes{};
    std::uint32_t precision{};
    Location location{};
    Owner owner{}; // most recent writer
    std::size_t dirty_bytes{}, readers{};
    bool writing{}, failed{};
};

struct ResidencyStats {
    // Fenced DMA payload, local snapshot/update/export copies, and calls to
    // synchronize or finish_exchange. Counts exclude driver-internal work.
    std::uint64_t h2d_bytes{}, d2h_bytes{}, local_bytes{}, synchronizations{}, allocations{};
    std::size_t cpu_bytes{}, device_bytes{}, pinned_bytes{}, physical_bytes{};
};

// Packed row-major FP32/FP64 snapshot. Passing a CUDA engine creates an
// engine-pinned CPU snapshot and a device mirror, with one fenced upload.
// Updates take effect under an exclusive version check. A read lease pins
// both allocations and the version. Separate read leases may coexist.
class Resident {
    struct State;
    std::shared_ptr<State> state_;
    State& get() const;

public:
    class Read {
        friend class Resident;
        std::shared_ptr<State> state_;
        mutable unsigned lanes_{};
        explicit Read(std::shared_ptr<State>);
    public:
        Read(Read&&) noexcept;
        Read& operator=(Read&&) = delete;
        ~Read();
        [[nodiscard]] ResidentKey key() const;
        [[nodiscard]] const void* host() const;
        // Use only on the supplied engine and indicated lane. Every pointer
        // expires at finish(). Do not race operations on one lease.
        [[nodiscard]] const void* device(bool bulk = false) const;
        // Fences all lanes requested with device() and reports errors.
        // Destruction also drains but cannot propagate an exception.
        // Use the engine's short host-exchange fence only for host I/O.
        void finish(bool host_exchange = false);
    };

    class DeviceWrite {
        friend class Resident;
        std::shared_ptr<State> state_;
        std::size_t offset_;
        bool bulk_;
        DeviceWrite(std::shared_ptr<State>, std::size_t, bool);
        ResidentKey close(bool publish);
    public:
        DeviceWrite(DeviceWrite&&) noexcept;
        DeviceWrite& operator=(DeviceWrite&&) = delete;
        ~DeviceWrite();
        // Bounded by the byte count supplied to write_device(). Submit
        // only on the requested engine lane. An abandoned write fails closed.
        [[nodiscard]] void* data() const;
        [[nodiscard]] ResidentKey commit();
    };

    Resident(std::size_t rows, std::size_t cols, std::uint32_t precision,
             std::span<const std::byte> snapshot,
             std::shared_ptr<detail::CudaEngine> engine = {}, MemoryLimits limits = {},
             std::shared_ptr<ResidencyBudget> shared_budget = {});
    Resident(const Resident&) = delete;
    Resident& operator=(const Resident&) = delete;
    Resident(Resident&&) noexcept = default;
    Resident& operator=(Resident&&) noexcept = default;

    [[nodiscard]] ResidentKey key() const;
    [[nodiscard]] ResidentInfo info() const;
    [[nodiscard]] ResidencyStats stats() const;
    [[nodiscard]] Read read() const;
    [[nodiscard]] Read read(ResidentKey) const;
    // Nonempty, scalar-aligned byte ranges. Updates are coalesced until
    // the other replica is requested. Stale or busy writes are rejected.
    [[nodiscard]] ResidentKey update(ResidentKey, std::size_t offset,
                                     std::span<const std::byte> patch);
    [[nodiscard]] DeviceWrite write_device(ResidentKey, std::size_t offset,
                                           std::size_t bytes, bool bulk = false);
    // Explicit full export. With a device, download through the pinned
    // snapshot and fence before touching the caller's destination.
    void readback(ResidentKey, std::span<std::byte> destination);
    void release(ResidentKey);
};

} // namespace axon::hetero
