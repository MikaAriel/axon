#include <axon/runtime.hpp>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>
#include <thread>

namespace {
using namespace axon;
void check(bool ok, int line = __builtin_LINE()) {
    if (!ok) throw std::runtime_error("numeric plan failure at " + std::to_string(line));
}

void rejected(const Runtime& rt, NumericOptions o, int expected, std::string_view reason = {}) {
    try { (void)rt.prepare_numeric(o); }
    catch (const NumericError& e) {
        check(e.status == expected && std::string_view(e.what()).contains(reason));
        return;
    }
    throw std::runtime_error("unexpected plan accepted");
}

template<class T>
void matrix(const Runtime& rt, unsigned id, unsigned m, unsigned n, unsigned k, unsigned pad) {
    auto o = numeric_options(AXON_NUMERIC_MATMUL, sizeof(T)*8, n);
    o.m = m;
    o.k = k;
    o.provider = id;
    o.lda = k + pad;
    o.ldb = n + 2 * pad;
    auto plan = rt.prepare_numeric(o);
    check(plan.provider() == id);
    std::vector<T> a((m - 1) * o.lda + k), b((k - 1) * o.ldb + n), c(m*n, -99);
    std::mt19937 random(1);
    auto value = [&] { return (int(random() % 1001) - 500) / T(333); };
    std::ranges::generate(a, value);
    std::ranges::generate(b, value);
    const auto original = a;
    check(!plan.validate(a.data(), a.size(), b.data(), b.size(), c.data(), c.size()));
    check(plan.validate(a.data(), a.size(), b.data(), b.size(), a.data(), c.size()) == AXON_ALIAS);
    check(plan.execute(a.data(), a.size()-1, b.data(), b.size(), c.data(), c.size()) == AXON_BAD_LAYOUT);
    check(plan.execute(a.data(), a.size(), b.data(), UINT64_MAX, c.data(), c.size()) == AXON_OVERFLOW);
    check(plan.execute(a.data(), a.size(), b.data(), b.size(), c.data(), c.size()-1) == AXON_BAD_LAYOUT);
    check(plan.execute(a.data(), a.size(), b.data(), b.size(), a.data(), c.size()) == AXON_ALIAS);
    check(a == original && std::ranges::all_of(c, [](T x){ return x == -99; }));
    check(!plan.execute(a.data(), a.size(), b.data(), b.size(), c.data(), c.size()));
    const long double eps = std::numeric_limits<T>::epsilon();
    for (unsigned i = 0; i < m; ++i)
        for (unsigned j = 0; j < n; ++j) {
            long double sum = 0, norm = 0;
            for (unsigned l = 0; l < k; ++l) {
                auto product = static_cast<long double>(a[i*o.lda+l]) * b[l*o.ldb+j];
                sum += product;
                norm += std::abs(product);
            }
            check(std::abs(c[i*n+j] - sum) <= 2 * eps * k * norm);
        }
    if (m == 1 && n == 1 && k == 1) {
        b[0] = 1;
        for (auto x : {std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity(),
                       -std::numeric_limits<T>::infinity()}) {
            a[0] = x;
            check(!plan.execute(a.data(), 1, b.data(), 1, c.data(), 1));
            check(std::isnan(x) ? std::isnan(c[0]) : x == c[0]);
        }
    }
}

template<class T>
void transforms(const Runtime& rt, unsigned id, unsigned n, bool real, bool inplace) {
    auto o = numeric_options(real ? AXON_NUMERIC_RFFT : AXON_NUMERIC_FFT, sizeof(T)*8, n);
    o.provider = id;
    o.inplace = inplace;
    auto forward = rt.prepare_numeric(o);
    ++o.op;
    auto backward = rt.prepare_numeric(o);
    std::vector<T> a(real ? n : 2*n), y(real ? 2*(n/2+1) : 2*n), restored(a.size());
    const auto req = forward.requirements();
    check(req.a_count == a.size() && !req.b_count && req.output_count == y.size());
    check(req.output_bytes == y.size()*sizeof(T) && !req.execution_scratch_bytes);
    check(req.table_bytes == (id == AXON_NUMERIC_AXON ? n*sizeof(T) : 0));
    check(backward.requirements().a_count == y.size() && backward.requirements().output_count == a.size());
    std::mt19937 random(n);
    std::ranges::generate(a, [&] { return (int(random()%501) - 250) / T(333); });
    const auto input = a;
    auto* dest = inplace ? a.data() : y.data();
    check(!forward.validate(a.data(), a.size(), nullptr, 0, dest, y.size()));
    check(forward.validate(a.data(), a.size(), nullptr, 0, dest, y.size()-1) == AXON_BAD_LAYOUT);
    check(forward.execute(a.data(), a.size(), nullptr, 0, dest, y.size()-1) == AXON_BAD_LAYOUT);
    check(forward.execute(a.data(), a.size(), nullptr, 0, inplace ? y.data() : a.data(),
                          y.size()) == AXON_ALIAS);
    check(a == input);
    check(!forward.execute<T>(a, std::span(dest, y.size())));
    if (!inplace) check(a == input);
    if (real) {
        y[1] = T(13);
        if (n > 1) y[n+1] = T(-7);
    }
    auto spectrum = y;
    auto* out = inplace ? a.data() : restored.data();
    check(!backward.execute(dest, y.size(), nullptr, 0, out, a.size()));
    if (!inplace) check(y == spectrum);
    const auto tolerance = 16 * std::numeric_limits<T>::epsilon() * (1 + std::log2(n));
    for (unsigned i = 0; i < a.size(); ++i) check(std::abs(out[i] - input[i]) <= tolerance);
}

template<math::Real T>
void typed(const Runtime& rt) {
    const T packed[]{1,2,3,4,5,6};
    const auto view = math::matrix(packed, 3);
    check(view.rows == 2 && view.cols == 3 && view.stride == 3 && view.data.data() == packed);
    const std::array<T,3> factors{1,2,3};
    std::array<T,2> result{};
    auto product = rt.prepare_gemv(view, factors, result);
    check(product.execute(view, factors, result) == AXON_OK && result == std::array<T,2>{14,32});
    for (std::size_t cols : {0,4,7}) {
        try { (void)math::matrix(packed, cols); check(false); }
        catch (const std::invalid_argument&) {}
    }
    try { (void)math::matrix(std::span<const T>{}, 1); check(false); }
    catch (const std::invalid_argument&) {}

    alignas(64) std::array<T,7> storage{-1, 1,2,0, 3,4,0};
    const math::MatrixView<T> a{std::span(storage).subspan(1), 2, 2, 3};
    alignas(64) std::array<T,4> out{-9,-9,-9,-9};
    auto matrix = rt.prepare_matmul(a, a, out);
    check(out[0] == -9 && storage[0] == -1);
    const auto req = matrix.requirements();
    check(req.a_count == 5 && req.b_count == 5 && req.output_count == 4);
    check(req.output_bytes == sizeof(out) && !req.execution_scratch_bytes && !req.table_bytes);
    check(req.calibration_bytes == 128 + 8 * sizeof(T));
    check(matrix.diagnostics().contains(sizeof(T) == 4 ? "\"alignment_mod64\":[4,4,0]" :
                                                       "\"alignment_mod64\":[8,8,0]"));
    check(matrix.execute(a, a, out) == AXON_OK);
    check(out == std::array<T,4>{7,10,15,22});
    auto other = a;
    other.stride = 2;
    check(matrix.execute(other, a, out) == AXON_BAD_LAYOUT);
    other = a;
    other.data = other.data.first(4);
    check(matrix.execute(other, a, out) == AXON_BAD_LAYOUT);
    check(matrix.execute(a, a, std::span(storage).first(4)) == AXON_ALIAS);
    try { (void)rt.prepare_matmul(a, a, std::span(storage).first(4)); check(false); }
    catch (const NumericError& e) { check(e.status == AXON_ALIAS); }
    try { (void)rt.prepare_numeric(matrix.options(), {1,0,0}); check(false); }
    catch (const NumericError& e) { check(e.status == AXON_BAD_LAYOUT); }
    // Different alignment is legal. The calibration layout never pins addresses.
    math::MatrixView<T> shifted{std::span(storage).first(5), 2, 2, 3};
    check(matrix.execute(shifted, a, out) == AXON_OK);
    check(out == std::array<T,4>{2,2,9,12});
    std::array<T,2> x{2,3}, y{};
    auto gemv = rt.prepare_gemv(a, x, y);
    check(gemv.options().n == 1 && gemv.options().ldb == 1 && gemv.options().lda == 3);
    check(gemv.execute(a, x, y) == AXON_OK && y == std::array<T,2>{8,18});
    check(gemv.execute(a, x, x) == AXON_ALIAS);
    y = {};
    check(math::gemv(a, x, y) == AXON_OK && y == std::array<T,2>{8,18});
}

void concurrent(const Runtime& rt, unsigned id) {
    auto o = numeric_options(id == AXON_NUMERIC_OPENBLAS ? AXON_NUMERIC_MATMUL : AXON_NUMERIC_FFT,32,64);
    if (o.op == AXON_NUMERIC_MATMUL) o.k = o.m = o.n;
    o.provider = id;
    o.slots = 2;
    auto plan = rt.prepare_numeric(o);
    std::atomic<bool> correct{true};
    auto run = [&](unsigned index) {
        std::vector<float> x(o.m ? 4096 : 128), y(x.size());
        x[0] = float(index+1);
        for (unsigned repeat = 0; repeat < 40; ++repeat) {
            if (plan.execute(x.data(), x.size(), o.m ? x.data() : nullptr, o.m ? x.size() : 0,
                             y.data(), y.size()) || y[0] != (o.m ? x[0]*x[0] : x[0])) correct = false;
        }
    };
    std::vector<std::jthread> workers;
    for (unsigned i = 0; i < 6; ++i) workers.emplace_back(run, i);
    workers.clear();
    check(correct);
}

#ifdef EXPECT_ONEMKL
void try_shared_fft(const Runtime& rt) {
    auto o = numeric_options(AXON_NUMERIC_FFT, 32, 16384);
    o.provider = AXON_NUMERIC_ONEMKL;
    o.slots = 1;
    auto plan = rt.prepare_numeric(o);
    constexpr unsigned threads = 4, repeats = 12;
    std::barrier start(threads);
    std::atomic<unsigned> executed{}, busy{}, errors{};
    auto run = [copy = plan, &start, &executed, &busy, &errors](unsigned i) {
        const auto req = copy.requirements();
        std::vector<float> a(req.a_count), out(req.output_count);
        a[0] = float(i + 1);
        for (unsigned j = 0; j < repeats; ++j) {
            std::ranges::fill(out, -1.0f);
            start.arrive_and_wait();
            auto code = copy.try_execute(a.data(), a.size(), nullptr, 0, out.data(), out.size());
            if (!code) {
                ++busy;
                if (!std::ranges::all_of(out, [](float v) {return v == -1.0f;})) ++errors;
            } else {
                ++executed;
                if (*code != AXON_OK || out[0] != a[0] || out[out.size() - 2] != a[0]) ++errors;
            }
        }
    };
    std::vector<std::jthread> workers;
    for (unsigned i = 0; i < threads; ++i) workers.emplace_back(run, i);
    workers.clear();
    // A single CPU may serialize all calls. Require progress every round.
    check(!errors && executed >= repeats && executed + busy == threads * repeats);
    std::cout << "shared FFT descriptor executed=" << executed << " busy=" << busy << '\n';
    std::vector<float> a(2 * o.n), out(a.size());
    check(plan.try_execute(a.data(), a.size(), nullptr, 0, out.data(), out.size()) == AXON_OK);
}
#endif

void dense_dispatch() {
    auto shape = numeric_options(AXON_NUMERIC_MATMUL, 32, 512);
    shape.m = shape.k = shape.n;
    RuntimeOptions options{.backend=Parallel::serial, .expected_calls=1000, .numeric_only=true};
    Runtime runtime(options);
    runtime.initialize();
    const auto& hw = runtime.plan().hardware;
    for (unsigned offset : {0u, 16u}) {
        const NumericAlignment alignment{offset, offset, offset};
        if (!offset && !(hw.avx2 && hw.fma)) continue; // no large synthetic trial on a board
        const auto p = runtime.prepare_numeric(shape, alignment);
        check(p.requirements().calibration_bytes == 4194304 + offset);
        check(p.diagnostics().contains(R"("calibration_peak_bytes":0)"));
#if defined(EXPECT_OPENBLAS) || defined(EXPECT_ONEMKL)
        if (hw.avx2 && hw.fma) {
            check(p.provider() != AXON_NUMERIC_AXON);
            check(p.diagnostics().contains(R"("reason":"dense_blas")"));
        }
#else
        check(p.provider() == AXON_NUMERIC_AXON);
#endif
    }
    const NumericAlignment misaligned{16, 16, 16};
    check(runtime.prepare_numeric(shape, misaligned, 1).provider() == AXON_NUMERIC_AXON);
    for (unsigned i = 0; i < 5; ++i) {
        auto restricted = options;
        if (i == 0) {
            restricted.pool_policy = PoolPolicy::required;
            restricted.memory_budget = restricted.frame_bytes;
        }
        if (i == 1) restricted.cache_only = true;
        if (i == 2) restricted.calibration_budget_bytes = 0;
        if (i == 3) restricted.optimization = Optimization::manual;
        if (i == 4) restricted.prepare_budget_us = 1;
        Runtime rt(restricted);
        rt.initialize();
        check(rt.prepare_numeric(shape, misaligned).provider() == AXON_NUMERIC_AXON);
    }
}

void cache_replay() {
    auto shape = numeric_options(AXON_NUMERIC_MATMUL, 32, 1024);
    shape.m = shape.k = shape.n;
    Runtime defaults({.backend=Parallel::serial, .numeric_only=true});
    defaults.initialize();
    auto large = defaults.prepare_numeric(shape);
    check(large.requirements().calibration_bytes == 16 * 1024 * 1024);
    check(large.diagnostics().contains("\"shortfall_bytes\":12582912"));
    check(large.diagnostics().contains("\"calibration_peak_bytes\":0"));
#if defined(EXPECT_OPENBLAS) || defined(EXPECT_ONEMKL)
    char path[] = "/tmp/axon-replay-XXXXXX";
    check(mkdtemp(path));
    struct Temp {
        const char* path;
        ~Temp() { std::error_code ec; std::filesystem::remove_all(path, ec); }
    } directory{path};
    shape.m = shape.k = shape.n = 64;
    RuntimeOptions opts{.cache_directory=path, .calibration_budget_bytes=65536,
                        .backend=Parallel::serial, .numeric_only=true};
    Runtime trainer(opts);
    trainer.initialize();
    auto measured = trainer.prepare_numeric(shape);
    check(measured.diagnostics().contains("\"cache\":\"written\""));
    check(measured.diagnostics().contains("\"calibration_peak_bytes\":65536"));
    opts.calibration_budget_bytes = 0;
    Runtime reader(opts);
    reader.initialize();
    auto replay = reader.prepare_numeric(shape);
    check(replay.diagnostics().contains("\"cache\":\"hit\""));
    check(replay.provider() == measured.provider());
    check(replay.diagnostics().contains("\"calibration_peak_bytes\":0"));
    auto changed = reader.prepare_numeric(shape, {4, 0, 0});
    check(changed.provider() == AXON_NUMERIC_AXON);
    check(changed.diagnostics().contains("\"reason\":\"calibration_budget\""));
    check(!changed.diagnostics().contains("libaxon_"));
#endif
}

void threaded_policy() {
    auto shape = numeric_options(AXON_NUMERIC_MATMUL, 32, 64);
    shape.m = shape.k = shape.n;
    shape.vendor_threads = 2;
    RuntimeOptions opts{.calibration_budget_bytes=0, .backend=Parallel::serial, .max_threads=1,
                        .numeric_only=true};
    Runtime single(opts);
    single.initialize();
    rejected(single, shape, AXON_BAD_LAYOUT);
    shape.provider = AXON_NUMERIC_OPENBLAS;
    rejected(single, shape, AXON_BAD_LAYOUT);
    shape.provider = AXON_NUMERIC_ONEMKL;
    rejected(single, shape, AXON_NUMERIC_UNAVAILABLE);
    auto fft = numeric_options(AXON_NUMERIC_FFT, 32, 32);
    fft.provider = AXON_NUMERIC_ONEMKL;
    fft.vendor_threads = 2;
    rejected(single, fft, AXON_BAD_LAYOUT, "vendor_threads");
    opts.max_threads = 2;
    Runtime rt(opts);
    rt.initialize();
#ifdef EXPECT_ONEMKL_THREADED
    if (rt.plan().cpu_limit < 2) {
        rejected(rt, shape, AXON_NUMERIC_UNAVAILABLE);
        return;
    }
    opts.cpus.assign(rt.plan().hardware.cpus.begin(), rt.plan().hardware.cpus.begin() + 2);
    Runtime placed(opts);
    placed.initialize();
    rejected(placed, shape, AXON_NUMERIC_UNAVAILABLE);
    auto product = rt.prepare_numeric(shape);
    auto slots = rt.plan().cpu_slots;
    check(slots->try_acquire(1));
    std::vector<float> a(4096, 1), y(4096, -1);
    check(product.validate(a.data(), a.size(), a.data(), a.size(), y.data(), y.size()) == AXON_OK);
    check(product.try_execute(a.data(), a.size(), a.data(), a.size(), y.data(), 0) == AXON_BAD_LAYOUT);
    check(!product.try_execute(a.data(), a.size(), a.data(), a.size(), y.data(), y.size()));
    check(product.execute(a.data(), a.size(), a.data(), a.size(), y.data(), y.size()) == AXON_NUMERIC_BUSY);
    check(std::ranges::all_of(y, [](float value) { return value == -1; }));
    slots->release(1);
    // Per-call limits must preserve the invoking worker's previous MKL policy.
    void* module = dlopen(product.module_path().c_str(), RTLD_LOCAL | RTLD_NOW | RTLD_NOLOAD);
    check(module);
    auto get = reinterpret_cast<int(*)()>(dlsym(module, "MKL_Get_Max_Threads"));
    auto set = reinterpret_cast<int(*)(int)>(dlsym(module, "MKL_Set_Num_Threads_Local"));
    auto limit = reinterpret_cast<int(*)()>(dlsym(module, "omp_get_thread_limit"));
    check(get && set && limit);
    const int prior = set(1);
    const int result = product.execute(a.data(), a.size(), a.data(), a.size(), y.data(), y.size());
    check(get() == 1);
    if (limit() >= 2) {
        check(result == AXON_OK);
        check(std::ranges::all_of(y, [](float value) { return value == 64; }));
        set(2);
        shape.vendor_threads = 1;
        auto serial = rt.prepare_numeric(shape);
        check(!serial.execute(a.data(), a.size(), a.data(), a.size(), y.data(), y.size()));
        check(get() == 2);
    } else check(result == AXON_NUMERIC_UNAVAILABLE);
    set(prior);
    dlclose(module);
    check(slots->try_acquire(2));
    slots->release(2);
#else
    rejected(rt, shape, AXON_NUMERIC_UNAVAILABLE);
#endif
}

void policy() {
    Runtime strict({.memory_budget=1024, .pool_policy=PoolPolicy::required, .calibration_budget_bytes=0});
    strict.initialize();
    auto shape = numeric_options(AXON_NUMERIC_FFT, 32, 16);
    rejected(strict, shape, AXON_BAD_LAYOUT);
    std::array<float,16> roots{};
    shape.twiddles = roots.data();
    shape.twiddle_count = roots.size();
    auto plan = strict.prepare_numeric(shape);
    check(roots[0] == 1 && plan.provider() == AXON_NUMERIC_AXON);
    std::array<float,32> x{};
    check(plan.execute(roots.data(),32,nullptr,0,x.data(),32) == AXON_ALIAS);
    shape = numeric_options(AXON_NUMERIC_MATMUL,64,2);
    shape.m = shape.k = 1;
    shape.provider = AXON_NUMERIC_ONEMKL;
    rejected(strict,shape,AXON_NUMERIC_UNAVAILABLE);

    Runtime rt({.calibration_budget_bytes=0});
    rt.initialize();
    shape.kernel = AXON_MATH_KERNEL_BASELINE;
    rejected(rt,shape,AXON_BAD_LAYOUT);
    shape.kernel = 0;
    shape.lda = UINT64_C(1) << 31;
    rejected(rt,shape,AXON_OVERFLOW);
    shape.provider = AXON_NUMERIC_AUTO;
    if (sizeof(void*) == 8) check(rt.prepare_numeric(shape).provider() == AXON_NUMERIC_AXON);
    shape.lda = 0;
    check(rt.prepare_numeric(shape).diagnostics().find("calibration_budget") != std::string::npos);
    shape.vendor_threads = 2;
    rejected(rt,shape,AXON_BAD_LAYOUT);
    shape.abi_version = 99;
    rejected(rt,shape,AXON_BAD_ABI);
    auto invalid = numeric_options(AXON_NUMERIC_RFFT,32,32);
    invalid.provider = AXON_NUMERIC_OPENBLAS;
    rejected(rt,invalid,AXON_BAD_LAYOUT,"OpenBLAS requires matmul");
    invalid.provider = AXON_NUMERIC_AUTO;
    invalid.precision = 16;
    rejected(rt,invalid,AXON_BAD_LAYOUT,"precision must be 32 or 64");
    invalid.precision = 32;
    invalid.slots = 65;
    rejected(rt,invalid,AXON_BAD_LAYOUT,"slots must be 0..64");
}
} // namespace

int main() {
    policy();
    dense_dispatch();
    cache_replay();
    threaded_policy();
    Runtime rt({.calibration_budget_bytes=65536, .backend=Parallel::serial});
    rt.initialize();
    typed<float>(rt);
    typed<double>(rt);
#ifdef EXPECT_ONEMKL
    try_shared_fft(rt);
#endif
    auto probe = numeric_options(AXON_NUMERIC_MATMUL,32,16);
    probe.m = probe.k = 16;
    auto automatic = rt.prepare_numeric(probe);
    std::cout << automatic.diagnostics() << '\n';
    for (unsigned id : {AXON_NUMERIC_AXON, AXON_NUMERIC_OPENBLAS, AXON_NUMERIC_ONEMKL}) {
        probe.provider = id;
#ifndef EXPECT_OPENBLAS
        if (id == AXON_NUMERIC_OPENBLAS) { rejected(rt, probe, AXON_NUMERIC_UNAVAILABLE); continue; }
#endif
#ifndef EXPECT_ONEMKL
        if (id == AXON_NUMERIC_ONEMKL) { rejected(rt, probe, AXON_NUMERIC_UNAVAILABLE); continue; }
#endif
        for (unsigned n : {1,8,32,64,128,256,512}) {
#if defined(__arm__) || defined(__aarch64__)
            if (n > 64) break; // keep emulated reference checks bounded
#endif
            matrix<float>(rt,id,n,n,n,0);
            matrix<double>(rt,id,n,n,n,0);
        }
        for (unsigned pad : {0, 3}) {
            matrix<double>(rt,id,17,1,37,pad);
            matrix<float>(rt,id,13,1,65,pad);
        }
        matrix<float>(rt,id,5,19,7,5);
        if (id != AXON_NUMERIC_OPENBLAS) {
            for (unsigned n = 1; n <= 65536; n *= 2)
                for (int mode = 0; mode < 3; ++mode) {
                    transforms<float>(rt,id,n,mode==2,mode==1);
                    transforms<double>(rt,id,n,mode==2,mode==1);
                }
        }
        concurrent(rt,id);
    }
}
