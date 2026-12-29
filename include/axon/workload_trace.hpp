#pragma once

#include <array>
#include <cstdint>
#include <iosfwd>
#include <memory>

namespace axon::workload {

// Application labels are numeric, never pointers. Zero denotes unknown.
struct Buffer {
    std::uint64_t id{}, version{}, generation{};
};
struct Context {
    std::uint64_t op{};
    Buffer input{}, output{};
    // Queue time before entry and relative deadline including this queue.
    std::uint64_t queue_ns{}, deadline_ns{}, correlation{};
};
enum class Kind : std::uint8_t { Product=1, Patch, Acquire, Release, Inference };

// Host timestamps are steady-clock nanoseconds. gpu_interval_ns is a CUDA
// event duration, available only when the caller requested a device trace.
struct Event : Context {
    std::uint64_t sequence{}, begin_ns{}, end_ns{}, sync_ns{}, cpu_ns{}, gpu_interval_ns{};
    std::uint64_t h2d{}, d2h{}, local{}, mapped{}, gdr{}, fences{};
    std::uint64_t rows{}, inner{}, columns{}, cpu_rows{}, gpu_rows{}, stride{};
    std::uint64_t offset{}, bytes{};
    Buffer cpu_weights{}, gpu_weights{};
    int device{-1};
    unsigned bits{};
    Kind kind{};
    bool failed{}, bound{};
};

struct Options {
    std::uint32_t capacity{4096};      // power of two, 2..65536
    std::uint32_t sample_every{1};     // first product, then every Nth
    bool async{true};
    std::uint32_t phase{};              // skip this many initial products (< N)
};
struct OpStats {
    std::uint64_t op{}, calls{}, misses{}, failed{}, total_ns{}, max_ns{};
};
struct BufferStats {
    Buffer last{};
    std::uint64_t first_ns{}, last_ns{}, reads{}, writes{}, reused_reads{}, releases{};
    bool weight{}, last_was_read{};
};
struct Summary {
    std::uint64_t seen{}, sampled{}, recorded{}, dropped{}, failed{}, misses{};
    std::uint64_t op_overflow{}, buffer_overflow{};
    std::array<OpStats,64> operations{};
    std::array<BufferStats,128> buffers{};
};
using Sink = void (*)(const Event&, void*) noexcept;

// One producer scope at a time. The consumer callback must outlive the
// recorder and all its scopes, never call finish(), and copy retained events.
class Recorder {
    struct State;
    std::shared_ptr<State> state_;
    friend class Scope;
public:
    explicit Recorder(Options = {}, Sink = nullptr, void* user = nullptr);
    ~Recorder();
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;
    // End all scopes first. Waits for the consumer and permanently closes.
    const Summary& finish();
};

namespace detail { struct Ticket; }

class Scope {
    friend struct detail::Ticket;
    inline static thread_local Scope* current_{};
    std::shared_ptr<Recorder::State> state_;
    Context context_{};
    Event* begin(Kind) noexcept;
    void end(bool failed) noexcept;
public:
    explicit Scope(Recorder&);
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    // Set on the producer thread only. Versions of application buffers are
    // caller-owned. Weight keys come from the resident shards automatically.
    void context(Context value) noexcept { context_=value; }
    void acquire(Buffer, std::uint64_t bytes) noexcept;
    void release(Buffer) noexcept;
};

namespace detail {
struct Ticket {
    Scope* scope;
    Event* event;
    explicit Ticket(Kind kind) noexcept : scope(Scope::current_), event(scope ? scope->begin(kind) : nullptr) {}
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    ~Ticket() { if (event) scope->end(true); }
    void success() noexcept {
        if (event) { scope->end(false); event=nullptr; }
    }
};
} // namespace detail

// Consumer-side JSON Lines export. No labels, strings or data from the app.
void write_json(std::ostream&, const Event&);

} // namespace axon::workload
