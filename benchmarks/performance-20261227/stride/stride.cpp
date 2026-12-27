// AXON FP64 GEMM. Same packing and pointer alignment in each control/candidate pair.
// A, B and output buffers are allocated once. The timed region uses only the public
// AXON math API plus the row copies explicitly flagged by the "copy" column.
#include <axon/math.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
constexpr int capacity = 129 * 129;
constexpr int rounds = 12, calls = 12, warm = 4;
constexpr int strides[] = {128,129,132,136,144,160,192,256,136};
constexpr int variants = std::size(strides);
struct Input {
    alignas(4096) double a[capacity], src[capacity];
    int reference[capacity];
    void prepare(int n, std::mt19937& rng) {
        for (int i = 0; i < n*n; ++i) {
            a[i] = int(rng()%17) - 8;
            src[i] = int(rng()%17) - 8;
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                int expected = 0;
                for (int k = 0; k < n; ++k)
                    expected += int(a[i*n+k]) * int(src[k*n+j]);
                reference[i*n+j] = expected;
            }
    }
};
static Input inputs[3];
alignas(4096) static double store[129*256 + 7*8], out[capacity+1];
struct Case {int n, ldb; bool copy;};
struct Block {int mode, variant;};
void run(unsigned seed) {
    if (sched_getcpu()!=3 || !(axon_math_kernels_v1(1) & AXON_MATH_KERNEL_AVX2))
        throw std::runtime_error("expected CPU 3 and AVX2");
    std::mt19937 rng(seed);
    for (int n=127; n<=129; ++n) inputs[n-127].prepare(n,rng);
    std::array<Block,2*(variants+2)> blocks{};
    int num = 0;
    for (int mode : {0,1})
        for (int v = 0; v < variants+2; ++v) blocks[num++] = {mode,v};
    std::puts("seed,round,block,position,role,requested,kernel,n,ldb,copy,offset_bytes,cpu,calls,elapsed_ns,verified");
    for (int r = 0; r < rounds; ++r) {
        int index = 0;
        const int offset = std::array{0,8,56}[r%3];
        auto* b = store + offset;
        std::shuffle(blocks.begin(),blocks.end(),rng);
        for (const auto [mode,v] : blocks) {
            const unsigned selected = mode ? AXON_MATH_KERNEL_AVX2 : AXON_MATH_KERNEL_AUTO;
            auto measure = [&](Case trial, int pos, const char* role) {
                const auto [n,stride,copy] = trial;
                const auto& data = inputs[n-127];
                const char* kernel = axon_math_matmul_path_f64(n,n,n,n,stride,selected);
                if (std::string_view(kernel)!="avx2_fma") throw std::runtime_error("kernel changed");
                auto fill = [&] {
                    for (int row=0; row<n; ++row)
                        std::copy_n(data.src+row*n,n,b+row*stride);
                };
                std::fill_n(b,n*stride,std::numeric_limits<double>::quiet_NaN());
                fill();
                auto gemm = [&] {
                    if (axon_math_matmul_f64(n,n,n,data.a,n*n,n,b,n*stride,stride,out,n*n,selected)!=0)
                        throw std::runtime_error("GEMM failed");
                };
                for (int j=0; j<warm; ++j) gemm();
                std::fill_n(out,n*n+1,std::numeric_limits<double>::quiet_NaN());
                out[n*n] = 123456.0;
                const int cpu = sched_getcpu();
                const auto start = std::chrono::steady_clock::now();
                for (int j=0; j<calls; ++j) {
                    if (copy) fill();
                    gemm();
                }
                const auto elapsed = std::chrono::steady_clock::now() - start;
                const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
                if (ns <= 0 || cpu!=3 || sched_getcpu()!=3 || out[n*n]!=123456.0 ||
                    !std::equal(out,out+n*n,data.reference))
                    throw std::runtime_error("incorrect result, output guard or CPU");
                std::printf("%u,%d,%d,%d,%s,%s,%s,%d,%d,%d,%d,%d,%d,%lld,1\n",
                    seed,r,index,pos,role,mode?"avx2":"auto",kernel,n,stride,int(copy),
                    offset*int(sizeof(double)),cpu,calls,static_cast<long long>(ns));
            };
            if (v>=variants) {
                const int n = v==variants ? 127 : 129;
                measure({n,n,false},0,"neighbor");
            } else {
                const bool first = (seed+r+v+mode)%2==0;
                for (int pos=0; pos<2; ++pos) {
                    if (first == (pos==0)) measure({128,128,false},pos,"control");
                    else measure({128,strides[v],v==variants-1},pos,"candidate");
                }
            }
            ++index;
        }
    }
}
}
int main(int argc, char** argv) try {
    if (argc!=2) return 2;
    run(std::stoul(argv[1]));
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
