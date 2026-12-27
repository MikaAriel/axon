// One callback for the complete warmed loop. The counters are opened for this thread only.
#include <axon/counters.hpp>
#include <axon/abi/math.h>
#include <cstdint>
#include <sstream>
#include <string>
using namespace std;

extern "C" const char *run_pmu(int (*work)()) {
    int status = -1;
    auto r = axon::counters::measure([&]{status=work();});
    ostringstream s;
    s << "{\"elapsed_ns\":" << r.elapsed_ns << ",\"status\":" << status << ",\"events\":{";
    bool first=true;
    for (const auto &e: r.events) {
        if (!first) s<<',';
        first=false;
        s << '"' << e.event << "\":{\"status\":\"" << e.status() << "\",\"error\":" << e.error
          << ",\"enabled_ns\":" << e.enabled_ns << ",\"running_ns\":" << e.running_ns << ",\"raw\":";
        if (e.raw) s<<*e.raw; else s<<"null";
        s<<'}';
    }
    static thread_local string result;
    result=s.str()+"}}";
    return result.c_str();
}

template<class T, class Function>
int run_matrix(Function fn, const T* a, const T* b, T* c, int m,int k,int n,int count) {
    for (int i=0;i<count;i++) {
        if (fn(m,n,k,a,m*k,k,b,k*n,n,c,m*n,0)) return 1;
    }
    return 0;
}
extern "C" int run_native(void* fn,void* a,void* b,void* out,int m,int k,int n,int bits,int calls){
    if (bits==32) return run_matrix(reinterpret_cast<decltype(&axon_math_matmul_f32_v1)>(fn),
        (float*)a,(float*)b,(float*)out,m,k,n,calls);
    return run_matrix(reinterpret_cast<decltype(&axon_math_matmul_f64_v1)>(fn),
        (double*)a,(double*)b,(double*)out,m,k,n,calls);
}
