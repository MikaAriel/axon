// Fault injection for an explicitly selected, idle hardware test device.
// Link with --wrap=cuEventRecord. No default CTest hardware invocation.
#include <axon/pcie.hpp>
#include <cuda.h>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace {
bool inject{};
unsigned records{};
}
extern "C" CUresult __real_cuEventRecord(CUevent, CUstream);
extern "C" CUresult __wrap_cuEventRecord(CUevent event, CUstream stream) {
    ++records;
    if (inject) return CUDA_ERROR_INVALID_HANDLE;
    return __real_cuEventRecord(event, stream);
}
int main(int argc, char** argv) {
    using namespace axon::pcie;
    if (argc != 2 || std::string_view(argv[1]) != "--check") return 2;
    Options options{0, 65536, 131072, 196608, 65536, false, false};
    for (Path path : {Path::pinned, Path::mapped, Path::gdr}) {
        Slot slot(options);
        slot.input(path)[0] = std::byte{123};
        inject = true;
        records = 0;
        bool failed = false;
        try { slot.execute(Direction::ping, path, 64); }
        catch (const std::runtime_error&) { failed = true; }
        if (!failed || records != 1 || slot.traffic().fallbacks || slot.traffic().h2d_bytes) return 1;
        inject = false;
        try { slot.execute(Direction::ping, Path::pinned, 64); return 1; }
        catch (const std::logic_error&) {}
        if (records != 1) return 1;
        slot.close();
        Slot next(options);
        next.input(path)[0] = std::byte{42};
        next.execute(Direction::ping, path, 64);
        if (next.output(path)[0] != std::byte{42} || records != 2) return 1;
        next.close();
    }
    std::puts("post-submit fault, poisoned slot, drain and recovery passed");
}
