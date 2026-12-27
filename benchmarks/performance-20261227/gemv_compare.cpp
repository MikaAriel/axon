// Linux. Run on one CPU with the two AXON math library paths as arguments.
#include <axon/math.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace {
template<class Function>
Function symbol(void* lib, const char* name) {
    auto ptr = reinterpret_cast<Function>(dlsym(lib, name));
    if (!ptr) std::exit(3);
    return ptr;
}
struct Library {
    void* handle;
    decltype(&axon_math_matmul_f32) multiply;
    decltype(&axon_math_matmul_path_f32) path;
    explicit Library(const char* file) : handle(dlopen(file, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) { std::fprintf(stderr, "%s\n", dlerror()); std::exit(2); }
        multiply = symbol<decltype(multiply)>(handle, "axon_math_matmul_f32");
        path = symbol<decltype(path)>(handle, "axon_math_matmul_path_f32");
    }
};
}
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    Library libs[]{Library(argv[1]), Library(argv[2])};
    using Clock = std::chrono::steady_clock;
    constexpr int repeats = 256;
    alignas(64) std::array<float, 1024*33> a;
    alignas(64) std::array<float, 33> b;
    alignas(64) std::array<float, 1024> c, reference;
    for (int i = 0; i < int(a.size()); ++i) a[i] = (i*17 + i/5) % 13 - 6;
    for (int i = 0; i < int(b.size()); ++i) b[i] = (i*7) % 11 - 5;
    std::puts("rows,k,pair,position,version,kernel,calls,elapsed_ns");
    for (int m : {32, 1024}) for (int k : {2,3,4,31,32,33}) {
        for (int i = 0; i < m; ++i) {
            reference[i] = 0;
            for (int j = 0; j < k; ++j) reference[i] += a[i*k+j]*b[j];
        }
        for (int r = -4; r < 40; ++r) for (int p = 0; p < 2; ++p) {
            int side = ((r + 4) % 2) ^ p;
            auto& lib = libs[side];
            c.fill(998877);
            auto start = Clock::now();
            for (int i = 0; i < repeats; ++i)
                if (lib.multiply(m, 1, k, a.data(), m*k, k, b.data(), k, 1,
                                 c.data(), m, AXON_MATH_KERNEL_AUTO) != AXON_OK) return 4;
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            for (int i = 0; i < m; ++i) if (reference[i] != c[i]) return 5;
            if (r >= 0) std::printf("%d,%d,%d,%d,%c,%s,%d,%lld\n", m,k,r,p,'A'+side,
                lib.path(m,1,k,k,1,AXON_MATH_KERNEL_AUTO),repeats,static_cast<long long>(ns));
        }
    }
}
