// Diagnostic for the strided C API, absent from NumPy's packed Python facade.
// Compare the two dispatch choices in the very same installed libaxon_math.
#include <axon/math.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

int main() {
    using clock = std::chrono::steady_clock;
    std::mt19937 rng(971);
    std::uniform_real_distribution<float> value(-1, 1);
    std::cout << "m,k,n,pad,round,first,repeats,baseline_ns,auto_ns\n";
    for (unsigned m : {6,7,8,9,10,11,12,17,31,64,256,4096,94240,1148550})
    for (unsigned k : {7,8,15,16,31,32,33,63,64})
    for (unsigned n = 2; n <= 7; ++n)
    for (unsigned pad : {0,1}) {
        if (m > 4096 && (n != 7 || k != 32)) continue;
        const auto as = k+pad, bs = n+pad;
        std::vector<float> a(m*as+pad), b(k*bs+pad), base(m*n+pad), candidate(m*n+pad);
        for (auto& x : a) x = value(rng);
        for (auto& x : b) x = value(rng);
        const int repeats = std::max(1, 10000/int(m*k));
        for (int trial = 0; trial <= 6; ++trial) {
            std::array<long long,2> ns{};
            for (int pos = 0; pos < 2; ++pos) {
                const bool scalar = (trial+pos) % 2;
                const auto mode = scalar ? AXON_MATH_KERNEL_BASELINE : AXON_MATH_KERNEL_AUTO;
                auto* out = (scalar ? base : candidate).data() + pad;
                const auto start = clock::now();
                for (int i = 0; i < repeats; ++i)
                    if (axon_math_matmul_f32(m,n,k,a.data()+pad,a.size()-pad,as,
                                             b.data()+pad,b.size()-pad,bs,out,n*m,mode)) return 1;
                ns[scalar] = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
            }
            if (std::memcmp(base.data(), candidate.data(), base.size()*sizeof(float))) return 2;
            if (trial) std::cout << m << ',' << k << ',' << n << ',' << pad << ',' << trial
                                 << ',' << trial%2 << ',' << repeats << ',' << ns[1] << ',' << ns[0] << '\n';
        }
    }
}
