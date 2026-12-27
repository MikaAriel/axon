// Independent benchmark executable. No FFTW dependency in AXON.
#include <axon/math.h>
#include <fftw3.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <random>
#include <sched.h>

using Clock = std::chrono::steady_clock;
template<class F> long long elapsed(F f) {
    auto start = Clock::now();
    f();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    int n = std::atoi(argv[1]), run = std::atoi(argv[2]);
    if (n != 256 && n != 1024 && n != 4096) return 1;
    const int calls = 262144/n;
    alignas(64) float input[4096]{}, table[4096]{}, output[4098]{};
    alignas(64) fftwf_complex bins[2049]{};
    float original[4096];
    std::minstd_rand rng(924 + run);
    for (int j=0; j<n; ++j)
        original[j] = input[j] = (int(rng()%2049)-1024)/1024.f;

    fftwf_plan plan{};
    auto prep_a = [&] {
        if (axon_math_fft_prepare_f32(n,table,n) != AXON_OK) std::exit(2);
    };
    auto prep_b = [&] {
        plan = fftwf_plan_dft_r2c_1d(n,input,bins,FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
        if (!plan) std::exit(3);
    };
    long long setup[2];
    for (int i=0; i<2; ++i) {
        int side = i ^ (run & 1);
        setup[side] = side ? elapsed(prep_b) : elapsed(prep_a);
    }
    // Direct double-precision DFT, no calls to either FFT library.
    std::complex<double> roots[4096], ref[2049]{};
    for (int i=0; i<n; ++i) roots[i] = std::polar(1., -2*std::numbers::pi*i/n);
    for (int k=0; k<=n/2; ++k)
        for (int j=0; j<n; ++j) ref[k] += double(original[j])*roots[(k*j)%n];

    auto axon = [&] {
        for (int i=0; i<calls; ++i)
            if (axon_math_rfft_f32(n,table,n,input,n,output,n+2,0,AXON_MATH_KERNEL_AUTO) != AXON_OK)
                std::exit(4);
    };
    auto fftw = [&] {
        for (int i=0; i<calls; ++i) fftwf_execute(plan);
    };
    for (int pair=-2; pair<20; ++pair) {
        int first = (pair+2+run)%2;
        long long times[2];
        double worst[2]{};
        for (int pos=0; pos<2; ++pos) {
            int side = first ^ pos;
            times[side] = side ? elapsed(fftw) : elapsed(axon);
            if (!std::equal(input,input+n,original)) return 5;
            for (int k=0; k<=n/2; ++k) for (int c=0; c<2; ++c) {
                double x = side ? bins[k][c] : output[2*k+c];
                double error = std::abs(x - (c ? ref[k].imag() : ref[k].real()));
                if (!(error <= 24*std::numeric_limits<float>::epsilon()*std::sqrt(n))) return 6;
                worst[side] = std::max(worst[side],error);
            }
        }
        if (pair >= 0)
            std::printf("%d,%d,%d,%d,%s,%s,%s,%d,%lld,%lld,%lld,%lld,%.9g,%.9g\n",
                sched_getcpu(),n,run,pair,first?"fftw":"axon",
                axon_math_rfft_path_f32(n,AXON_MATH_KERNEL_AUTO),fftwf_version,calls,
                setup[0],setup[1],times[0],times[1],worst[0],worst[1]);
    }
    fftwf_destroy_plan(plan);
}
