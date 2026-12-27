// Optional diagnostic bridge for CUDA toolkits shipping header-only NVTX 3.
// c++ -O2 -shared -fPIC -I/usr/local/cuda/include tools/trace_gpu_nvtx.cpp -ldl -o nvtx.so
#include <nvtx3/nvToolsExt.h>

extern "C" int axonTracePush(const char* name) { return nvtxRangePushA(name); }
extern "C" int axonTracePop() { return nvtxRangePop(); }
