#include "inference_linear.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
using axon::inference::detail::linear_tiles;
using axon::inference::detail::linear_vector;
using std::size_t;

void check(bool ok) {
    if (!ok) throw std::runtime_error("linear tile boundary or arithmetic mismatch");
}

void compare(const float* a, const float* b, const float* bias, float* y,
             size_t m, size_t k, size_t n) {
    for (bool relu : {false,true}) {
        linear_tiles(a,b,bias,y,m,k,n,relu);
        for (size_t i=0; i<m; ++i) for (size_t j=0; j<n; ++j) {
            float value=0;
            for (size_t p=0; p<k; ++p)
                value=std::fma(a[i*k+p],b[p*n+j],value);
            value+=bias[j];
            if (relu && value<0) value=0;
            const float actual=y[i*n+j];
            check(std::isnan(value) ? std::isnan(actual) :
                  std::bit_cast<std::uint32_t>(value)==std::bit_cast<std::uint32_t>(actual));
        }
    }
}

void exercise(float* a, float* b, float* bias, float* y, size_t m, size_t k, size_t n) {
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> dist(-3.f,3.f);
    for (size_t i=0; i<m*k; ++i) a[i]=dist(rng);
    for (size_t i=0; i<k*n; ++i) b[i]=dist(rng);
    for (size_t i=0; i<n; ++i) bias[i]=dist(rng);
    compare(a,b,bias,y,m,k,n);
}

void unaligned() {
    constexpr float sentinel=12345.f;
    for (size_t m=1; m<=9; ++m) for (size_t k : {1,3,8,17,131}) {
        for (size_t n : {8,16,24,32,40,56}) {
            // The first float offsets each base. Keep the final input
            // element at the allocation boundary for sanitizer builds.
            std::vector<float> a(m*k+1),b(k*n+1),bias(n+1),y(m*n+2,sentinel);
            exercise(a.data()+1,b.data()+1,bias.data()+1,y.data()+1,m,k,n);
            check(y.front()==sentinel && y.back()==sentinel);
        }
    }
}

void vector_case(float* x, float* w, float* bias, float* y, size_t k, size_t n) {
    std::mt19937 rng(97);
    std::uniform_real_distribution<float> dist(-0.25f,0.25f);
    for (size_t i=0; i<k; ++i) x[i]=dist(rng);
    for (size_t i=0; i<n*k; ++i) w[i]=dist(rng);
    for (size_t i=0; i<n; ++i) bias[i]=dist(rng);
    for (bool relu : {false,true}) {
        linear_vector(x,w,bias,y,k,n,relu);
        for (size_t i=0; i<n; ++i) {
            double expected=0;
            for (size_t p=0; p<k; ++p) expected+=double(x[p])*w[i*k+p];
            expected+=bias[i];
            if (relu && expected<0) expected=0;
            check(std::isfinite(y[i]) && std::abs(y[i]-expected)<=1e-5+1e-4*std::abs(expected));
        }
    }
}

void vectors() {
    for (size_t k : {8,16,24,32,40,120,128,784}) {
        for (size_t n : {1,2,3,4,5,6,7,8,9,10,15,16,17,31,33,127,128,129}) {
            std::vector<float> x(k+1),w(n*k+1),bias(n+1),y(n+2,12345.f);
            vector_case(x.data()+1,w.data()+1,bias.data()+1,y.data()+1,k,n);
            check(y.front()==12345.f && y.back()==12345.f);
        }
    }
    for (size_t k : {0,1,7,9,15,17,783}) {
        try {
            linear_vector(nullptr,nullptr,nullptr,nullptr,k,1,false);
            check(false);
        } catch (const std::invalid_argument&) {}
    }
    using F=std::numeric_limits<float>;
    const float x[]{1,0,0,0,0,0,0,0};
    float w[7*8]{};
    const float bias[]{F::infinity(),-F::infinity(),F::quiet_NaN(),1,-1,0,0};
    w[6*8]=F::quiet_NaN();
    float y[7]{};
    linear_vector(x,w,bias,y,8,7,true);
    check(y[0]==F::infinity() && y[1]==0 && std::isnan(y[2]) && y[3]==1);
    check(y[4]==0 && y[5]==0 && std::isnan(y[6]));
}

#if defined(__linux__)
void protected_ends() {
    // End each operand exactly at an inaccessible page. Any speculative
    // fourth row, second vector load, or wide final store faults the test.
    const long size=sysconf(_SC_PAGESIZE);
    check(size>=4096);
    const auto page=size_t(size);
    void* block=mmap(nullptr,8*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    check(block!=MAP_FAILED);
    auto end=[&](size_t i) { return static_cast<std::byte*>(block)+(2*i+1)*page; };
    for (size_t i=0; i<4; ++i) check(mprotect(end(i),page,PROT_NONE)==0);
    auto operand=[&](size_t i, size_t count) {
        check(count*sizeof(float)<=page);
        return ::new (end(i)-count*sizeof(float)) float[count];
    };
    for (size_t m=1; m<=7; ++m) for (size_t n : {8,16,24,40}) {
        constexpr size_t k=13;
        exercise(operand(0,m*k),operand(1,k*n),operand(2,n),operand(3,m*n),m,k,n);
    }
    for (size_t k : {8,16,24,40}) for (size_t n : {1,2,3,4,5,6,7,10,13}) {
        vector_case(operand(0,k),operand(1,n*k),operand(2,n),operand(3,n),k,n);
    }
    check(munmap(block,8*page)==0);
}
#endif

void special_values() {
    using F=std::numeric_limits<float>;
    const float x[]{0.25f,0.f,-1.f};
    const float w[]{-F::denorm_min(),F::infinity(),-F::infinity(),F::quiet_NaN(),
                    -F::infinity(),-1.f,0.f,F::max()};
    const float bias[]{-0.f,0,0,0,F::infinity(),0,F::quiet_NaN(),F::max()};
    float y[24]{};
    compare(x,w,bias,y,3,1,8);
    check(y[0]==0.f && std::signbit(y[0]));
    try {
        linear_tiles(x,w,bias,y,1,1,7,false);
        check(false);
    } catch (const std::invalid_argument&) {}
}
} // namespace
#endif

int main() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        unaligned();
        vectors();
#if defined(__linux__)
        protected_ends();
#endif
        special_values();
        return 0;
    }
#endif
    std::cout << "AVX2/FMA unavailable, skipping linear tile test\n";
    return 77;
}
