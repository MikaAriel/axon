#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

// Experimental C++ slot, independent of Array and the default CUDA policy.
namespace axon::pcie {
enum class Path { staged, pinned, mapped, batch, gdr, avx2, avx512, movdir64b };
enum class Direction { h2d, d2h, ping };

struct Options {
    int device{};
    std::size_t capacity{};
    std::size_t pinned_limit{};
    std::size_t device_limit{};
    std::size_t bar_limit{}; // zero disables GDRCopy
    bool batch{};
    bool competing_copy{}; // isolated benchmark only
};
struct Traffic {
    std::uint64_t h2d_bytes{}, d2h_bytes{}, mapped_bytes{}, host_bytes{}, gdr_bytes{}, fallbacks{};
};
// Trusted caller enqueues a size-preserving operation in the current context.
// The stream (CUstream) and the two CUDA addresses are borrowed for this call.
// Read src, write all n bytes to dst, use only this stream, throw on failure.
// Do not retain addresses, change context, re-enter or destroy the slot.
struct DeviceStep {
    void (*enqueue)(void* user, void* stream, std::uint64_t dst,
                    std::uint64_t src, std::size_t n);
    void* user{};
};
struct Sample {
    Path actual;
    std::uint64_t submit_ns, completion_ns;
};
struct Info {
    char name[128]{};
    int driver{}, headers{}, cc{};
    bool mapped{}, batch{}, gdr_ready{}, avx2{}, avx512{}, movdir64b{};
    const char* gdr{};
    std::uint64_t gdr_setup_ns{};
};

// Single owner. Construct, access spans, execute and destroy on the same
// thread. Serialize GDRCopy users process-wide. No address is caller supplied.
// All spans expire on close or destruction. A failed submission poisons the slot.
class Slot final {
public:
    explicit Slot(Options);
    ~Slot();
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    [[nodiscard]] const Info& info() const noexcept;
    [[nodiscard]] const Traffic& traffic() const noexcept;
    // Staged uses ordinary memory. All other routes share pinned memory.
    std::span<std::byte> input(Path);
    std::span<const std::byte> output(Path) const;
    void seed_device(std::size_t); // pinned input -> source for D2H
    void inspect_result(std::size_t); // H2D consumer -> pinned output, outside timing
    // H2D includes a GPU consumer. Ping returns its result to the host.
    // D2H and inspection require a seeded or computed result of sufficient
    // size. Mapped ping writes only host output and invalidates that result.
    // Completion includes the event wait and any staged output copy.
    Sample execute(Direction, Path, std::size_t);
    // Replace the identity consumer with application work on H2D or ping.
    Sample apply(Direction, Path, std::size_t, DeviceStep);
    void close(); // explicit, reports cleanup failures
private:
    struct State;
    std::unique_ptr<State> s_;
};
} // namespace axon::pcie
