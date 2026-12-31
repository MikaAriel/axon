#pragma once
#include <axon/array.hpp>

namespace axon::detail {
// Optional preallocated event instrumentation for a synchronous host
// exchange. All marks run inside the same lane lock, outside graph capture.
struct OperatorExchange {
    const Array* input;
    Array* output;
    void* timing{};
    void (*record)(void*,unsigned){};
    void mark(unsigned index) const { if (record) record(timing,index); }
    void run(const OperatorChain&,bool require_replay) const;
};
} // namespace axon::detail
