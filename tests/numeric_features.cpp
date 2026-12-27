#include <axon/array.hpp>
#include <axon/task/graph.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {
using namespace axon;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)

template<class T>
constexpr unsigned bits = 8 * sizeof(T);

template<class T>
void lease(const ArrayContext& ctx) {
    using Storage = std::array<T, 8>;
    std::weak_ptr<Storage> owner;
    ArrayRead retained;
    {
        auto values = std::make_shared<Storage>(Storage{1,2,3,4,5,6,7,8});
        owner = values;
        auto a = ctx.borrow({values->data(), sizeof(Storage), 4, 1, 1, bits<T>, 1, -1, 0}, values);
        auto slice = a.rows(1, 3).rows(1, 2);
        auto read = slice.try_read();
        CHECK(read && read.bytes().size() == 4 * sizeof(T));
        retained = std::move(read);
        CHECK(!read && read.bytes().empty());
    }
    CHECK(!owner.expired() && retained);
    const T expected[]{5,6,7,8};
    CHECK(std::memcmp(retained.bytes().data(), expected, sizeof(expected)) == 0);
    retained = {};
    CHECK(owner.expired());
}

template<class T>
void matmul(const ArrayContext& ctx) {
    // Different row strides and nonzero padding detect accidental packed reads.
    T left[]{1,2,3,99,4,5,6}, right[]{2,3,98,97,96,4,5,95,94,93,6,7};
    T result[]{-9,-1,-1,-1,-1,-9};
    auto a = ctx.borrow({left, sizeof(left), 2, 3, 4, bits<T>, 0, -1, 0});
    auto b = ctx.borrow({right, sizeof(right), 3, 2, 5, bits<T>, 0, -1, 0});
    auto y = ctx.borrow({result+1, 4*sizeof(T), 2, 2, 2, bits<T>, 0, -1, 1});
    auto plan = ctx.prepare_matmul(a, b, y);
    auto packed = ctx.borrow({right, sizeof(right), 3, 2, 2, bits<T>, 0, -1, 0});
    try {
        plan.execute(a, packed, y);
        throw std::runtime_error("changed stride accepted");
    } catch (const NumericError& e) {
        CHECK(e.status == AXON_BAD_LAYOUT);
    }
    CHECK(y.generation() == 0 && result[1] == -1 && result[4] == -1);
    plan.execute(a, b, y);
    CHECK(y.generation() == 1 && result[0] == -9 && result[5] == -9);
    CHECK(result[1] == 28 && result[2] == 34 && result[3] == 64 && result[4] == 79);
}

template<class T>
void spectrum(const ArrayContext& ctx) {
    // The DFT of an impulse delayed by N/4 has phase -pi*k/2 at bin k.
    constexpr unsigned n = 64;
    constexpr T eps = 32 * std::numeric_limits<T>::epsilon();
    T x[n]{}, bins[n+2]{};
    auto input = ctx.borrow({x, sizeof(x), n, 1, 1, bits<T>, 0, -1, 0});
    auto output = ctx.borrow({bins, sizeof(bins), n/2+1, 1, 1, bits<T>, 1, -1, 1});
    auto plan = ctx.prepare(numeric_options(AXON_NUMERIC_RFFT, bits<T>, n), input, {}, output);
    constexpr T re[]{1,0,-1,0}, im[]{0,-1,0,1};
    for (T amplitude : {T(1), T(-2)}) {
        x[n/4] = amplitude;
        plan.execute(input, {}, output);
        for (unsigned k = 0; k <= n/2; ++k) {
            CHECK(std::abs(bins[2*k] - amplitude*re[k%4]) <= eps);
            CHECK(std::abs(bins[2*k+1] - amplitude*im[k%4]) <= eps);
        }
    }
    CHECK(output.generation() == 2);
}

template<class T>
void graph(const ArrayContext& ctx) {
    using V = task::GraphValue;
    constexpr unsigned n = 16;
    T a[n*2]{}, x[]{2, -1}, y[n]{};
    for (unsigned i = 0; i < n; ++i) {
        a[2*i] = T(i);
        a[2*i+1] = 1;
    }
    Array inputs[]{
        ctx.borrow({a, sizeof(a), n, 2, 2, bits<T>, 0, -1, 0}),
        ctx.borrow({x, sizeof(x), 2, 1, 1, bits<T>, 0, -1, 0})};
    auto out = ctx.borrow({y, sizeof(y), n, 1, 1, bits<T>, 0, -1, 1});
    auto mul = numeric_options(AXON_NUMERIC_MATMUL, bits<T>, 1);
    mul.m = n;
    mul.k = 2;
    // The sink comes first in the description. Only one execution slot exists.
    const task::ArrayNode nodes[]{
        {numeric_options(AXON_NUMERIC_IRFFT, bits<T>, n), V::node(2)},
        {mul, V::input(0), V::input(1)},
        {numeric_options(AXON_NUMERIC_RFFT, bits<T>, n), V::node(1)}};
    task::ArrayGraphPlan plan(ctx, nodes, inputs, out);
    CHECK(plan.intermediate_bytes_per_slot() == (2*n+2)*sizeof(T));
    auto budget = ctx.managed_budget();
    const auto stats = budget->stats();
    auto hold = budget->reserve(stats.limit_bytes - stats.reserved_bytes);
    {
        auto read = out.try_read();
        CHECK(read && plan.try_execute(inputs, out) == AXON_NUMERIC_BUSY);
        CHECK(out.generation() == 0 && y[0] == 0 && y[n-1] == 0);
    }
    for (T offset : {T(-1), T(3)}) {
        x[1] = offset;
        CHECK(plan.try_execute(inputs, out) == AXON_OK);
        for (unsigned i = 0; i < n; ++i)
            CHECK(std::abs(y[i] - (2*T(i)+offset)) <= 128*std::numeric_limits<T>::epsilon());
    }
    CHECK(out.generation() == 2 && budget->stats().failures == stats.failures);
}

template<class T>
void run(std::string_view name, const ArrayContext& ctx) {
    if (name == "array_lease") lease<T>(ctx);
    else if (name == "array_matmul") matmul<T>(ctx);
    else if (name == "array_spectrum") spectrum<T>(ctx);
    else if (name == "array_graph") graph<T>(ctx);
    else throw std::invalid_argument("unknown array test");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected one array test name");
    auto budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    RuntimeOptions options;
    options.numeric_only = true;
    options.calibration_budget_bytes = 0;
    options.managed_budget = budget;
    Runtime rt(options);
    rt.initialize();
    auto ctx = rt.arrays({.device=ArrayOptions::cpu, .copy_never=true});
    const auto base = budget->stats().reserved_bytes;
    run<float>(argv[1], ctx);
    CHECK(budget->stats().reserved_bytes == base);
    run<double>(argv[1], ctx);
    CHECK(budget->stats().reserved_bytes == base);
    std::cout << "PASS " << argv[1] << " FP32 FP64\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
