#include <axon/split_attention.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace axon::experimental;
using Tail = AttentionPlacement::Tail;
using Algorithm = AttentionPlacement::Algorithm;
using Schedule = SplitAttention::Schedule;
using Floats = std::vector<float>;
using Mask = std::vector<std::uint8_t>;
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

void check(bool good, std::source_location location = std::source_location::current()) {
    if (!good) throw std::runtime_error("attention check failed at line " + std::to_string(location.line()));
}

template<class Exception = std::invalid_argument>
void rejects(auto fn, std::source_location location = std::source_location::current()) {
    try { fn(); } catch (const Exception&) { return; }
    check(false, location);
}

void compare(AttentionShape s, AttentionPlacement p, Floats q, const Floats& k,
             const Floats& v, const Mask& mask = {}) {
    SplitAttention plan(s, p, k, v, mask);
    Floats output(q.size());
    for (int pass = 0; pass < 2; ++pass) {
        const auto expected = attention_reference(s, q, k, v, mask);
        for (const auto schedule : {Schedule::sequential, Schedule::concurrent}) {
            std::ranges::fill(output, nan);
            plan.run(q, output, schedule);
            for (size_t i = 0; i < output.size(); ++i)
                check(std::abs(output[i] - expected[i]) <= 5e-5 + 2e-4 * std::abs(expected[i]));
        }
        for (auto& x : q) x *= -.75f;
    }
}

void masks(Tail tail) {
    // NaNs in padded rows, an all-masked Q, both possible empty partials,
    // unequal denominators, and independent row masks in a single call.
    AttentionShape s{.queries = 4, .tokens = 5, .width = 1};
    Floats k{0, 0, 0, 0, nan}, v{1, 4, 7, 9, nan}, q{1, nan, 1, 1}, out(4, nan);
    Mask mask{1, 1, 1, 0, 0,   0, 0, 0, 0, 0,   1, 0, 0, 0, 0,   0, 0, 1, 1, 0};
    SplitAttention plan(s, {2, tail}, k, v, mask);
    std::ranges::fill(k, nan);
    std::ranges::fill(v, nan);
    std::ranges::fill(mask, 0);
    plan.run(q, out, Schedule::concurrent);
    check(out == Floats({4, 0, 1, 8}));
    q[2] = nan;
    rejects([&] { plan.run(q, out); });

    // Force extreme but finite logits in opposite partitions. Directly
    // averaging the two partial means (or exponentiating raw scores) fails.
    compare({.tokens = 4, .width = 1}, {2, tail}, {1},
            {10000, 9999, -9999, -10000}, {2, 4, 100, 300});
    // Inclusive causal positions are independent of this shard's start.
    s = {.queries = 3, .tokens = 5, .width = 1, .causal_start = 1};
    SplitAttention causal(s, {2, tail}, Floats(5, 0), Floats{2, 4, 6, 8, nan});
    out.resize(3);
    causal.run(Floats(3, 1), out);
    check(out == Floats({3, 4, 5}));
}

void layouts(Tail tail) {
    std::mt19937 gen(1459);
    auto values = [&](size_t n) {
        Floats data(n);
        for (auto& x : data) x = float(int(gen() % 257) - 128) / 64;
        return data;
    };
    AttentionShape s{.batches = 2, .query_heads = 4, .kv_heads = 2, .queries = 3,
                     .tokens = 271, .width = 37, .causal_start = 263};
    const auto rows = s.batches * s.query_heads * s.queries;
    const auto elements = s.batches * s.kv_heads * s.tokens * s.width;
    auto k = values(elements), v = values(elements), q = values(rows * s.width);
    Mask mask(rows * s.tokens);
    for (auto& x : mask) x = gen() % 3 != 0;
    compare(s, {13, tail}, q, k, v, mask);  // remainder tile and feature group
    compare(s, {0, tail}, q, k, v, mask);
    if (tail == Tail::cpu) {
        compare(s, {s.tokens, tail}, q, k, v, mask);
        compare(s, {s.tokens - 1, tail}, q, k, v, mask);
    } else {
        compare(s, {0, Tail::streaming}, q, k, v, mask);
    }

    s = {.batches = 2, .query_heads = 4, .kv_heads = 2, .tokens = 2, .width = 1};
    Floats out(8);
    SplitAttention grouped(s, {1, tail}, Floats(8, 0), Floats{0, 2, 2, 4, 4, 6, 6, 8});
    grouped.run(Floats(8, 1), out);
    check(out == Floats({1, 1, 3, 3, 5, 5, 7, 7}));

    s = {.query_heads = 2, .kv_heads = 2, .tokens = 1025, .width = 64};
    compare(s, {512, tail}, values(128), values(1025 * 128), values(1025 * 128));
}

void long_tail(Tail tail) {
    // Every term after the first is smaller than half an FP32 ULP at one,
    // but together they shift the result well beyond the error budget.
    constexpr size_t n=32768;
    Floats k(n,-17.f);
    k[0]=0;
    for (float base : {0.f, .5f}) {
        Floats v(n,base);
        v[0]=1;
        compare({.tokens=n,.width=1}, {0,tail}, {1}, k,v);
        compare({.tokens=n,.width=1}, {n/2+1,tail}, {1}, k,v);
    }
}

void dense_contracts() {
    const AttentionShape shape{.queries=32,.tokens=64,.width=64};
    const AttentionPlacement batch{.tail=Tail::resident,.algorithm=Algorithm::batched};
    const AttentionPlacement fused{.tail=Tail::resident,.algorithm=Algorithm::fused,.replay=true};
    const auto b=SplitAttention::storage(shape,batch), f=SplitAttention::storage(shape,fused);
    auto warp=fused;
    warp.algorithm=Algorithm::warp;
    const auto w=SplitAttention::storage(shape,warp);
    check(w.device_bytes==f.device_bytes && w.peak_pinned_bytes==f.peak_pinned_bytes);
    rejects([&] { SplitAttention::storage({.tokens=129,.width=64},warp); });
    rejects([&] { SplitAttention::storage({.tokens=16,.width=32},warp); });
    rejects([&] { SplitAttention::storage(shape,{.algorithm=Algorithm::warp}); });
    const size_t payload=32*64*sizeof(float), kv=2*64*64*sizeof(float);
    for (auto plan : {b,f}) {
        check(!plan.host_bytes && plan.pinned_bytes==2*payload && plan.peak_pinned_bytes==2*payload+kv);
        check(plan.prepare_h2d_bytes==kv && plan.h2d_bytes==payload && plan.d2h_bytes==payload);
    }
    check(f.device_bytes==kv+2*payload && b.device_bytes>=f.device_bytes+payload);
    auto tight=fused;
    tight.budget_bytes=f.peak_pinned_bytes+f.device_bytes-1;
    rejects<std::length_error>([&] { SplitAttention::storage(shape,tight); });
    rejects([&] { SplitAttention::storage(shape,{.replay=true}); });
    rejects([&] { SplitAttention::storage(shape,{.algorithm=Algorithm::blocked,.replay=true}); });
    rejects([&] { SplitAttention::storage(shape,{.algorithm=Algorithm::batched}); });
    rejects([&] { SplitAttention::storage(shape,{.tail=Tail::streaming,.algorithm=Algorithm::batched}); });
    rejects([&] { SplitAttention::storage(shape,{.tail=Tail::resident,.algorithm=Algorithm::blocked}); });
    rejects([&] { SplitAttention::storage(shape,{.host_tokens=1,.tail=Tail::resident,.algorithm=Algorithm::fused}); });
    rejects([&] { SplitAttention::storage(shape,{.algorithm=static_cast<Algorithm>(999)}); });
    rejects([&] { SplitAttention::storage({.tokens=0,.width=64},batch); });
    rejects([&] { SplitAttention::storage({.tokens=64,.width=64,.causal_start=0},batch); });
    rejects([&] { SplitAttention::storage({.tokens=129,.width=64},fused); });
    rejects([&] { SplitAttention::storage({.tokens=64,.width=63},fused); });
    rejects([&] { SplitAttention::storage({.tokens=129,.width=64},{.algorithm=Algorithm::blocked}); });
    if constexpr (sizeof(size_t)>=8) {
        const size_t limit=std::numeric_limits<int>::max();
        rejects([&] { SplitAttention::storage({.queries=limit+1,.tokens=1,.width=64},fused); });
        rejects([&] { SplitAttention::storage({.batches=limit,.tokens=2,.width=1},batch); });
        rejects<std::length_error>([&] {
            SplitAttention::storage({.queries=limit,.tokens=limit-256,.width=1},batch);
        });
    }
}

void dense_faults(AttentionPlacement p) {
    const AttentionShape shape{.queries=1,.tokens=7,.width=64};
    auto k=Floats(7*64,2), v=Floats(7*64,1);
    const auto bounds=SplitAttention::storage(shape,p);
    p.budget_bytes=bounds.host_bytes+bounds.peak_pinned_bytes+bounds.device_bytes;
    auto low=p;
    --low.budget_bytes;
    rejects<std::length_error>([&] { SplitAttention too_large(shape,low,k,v); });
    rejects([&] { SplitAttention bad(shape,p,Floats(7*64,nan),v); });
    rejects([&] { SplitAttention bad(shape,p,k,Floats(7*64,nan)); });
    SplitAttention plan(shape,p,k,v);
    // Preparation must snapshot the operands, including for replay.
    std::ranges::fill(k,nan);
    std::ranges::fill(v,nan);
    Floats q(64,1), out(64,nan);
    rejects([&] { plan.run(Floats(64,nan),out); });
    rejects([&] { plan.run(q,std::span(out).first(63)); });
    rejects<std::overflow_error>([&] { plan.run(Floats(64,std::numeric_limits<float>::max()),out); });
    plan.run(q,q);
    for (auto x:q) check(std::abs(x-1)<1e-5);

    // Only the first visible logit overflows, toward negative infinity.
    // Its exponential would be zero and leave an apparently finite answer.
    std::ranges::fill(k,0);
    std::ranges::fill(v,1);
    std::ranges::fill(q,0);
    k[0]=-2;
    q[0]=std::numeric_limits<float>::max();
    SplitAttention negative(shape,p,k,v);
    rejects<std::overflow_error>([&] { negative.run(q,out,Schedule::concurrent); });
    if (p.algorithm==Algorithm::standard) {
        Mask keep(shape.tokens,1);
        keep[0]=0;
        SplitAttention hidden(shape,p,k,v,keep);
        hidden.run(q,out);
        for (auto x:out) check(std::abs(x-1)<1e-5);
    }
    q[0]=1;
    negative.run(q,out);
    for (auto x:out) check(std::abs(x-1)<1e-5);
}

void vectorized() {
    const AttentionPlacement p{.algorithm=Algorithm::vectorized};
    const AttentionShape s{.queries=5,.tokens=17,.width=64};
    rejects([&] { SplitAttention::storage({.tokens=129,.width=64},p); });
    rejects([&] { SplitAttention::storage({.tokens=16,.width=32},p); });
    rejects([&] { SplitAttention::storage({.tokens=16,.width=64,.causal_start=0},p); });
    rejects([&] { SplitAttention::storage(s,{.host_tokens=1,.algorithm=Algorithm::vectorized}); });
    rejects([&] { SplitAttention::storage(s,{.tail=Tail::resident,.algorithm=Algorithm::vectorized}); });
    rejects([&] { SplitAttention::storage(s,{.algorithm=Algorithm::vectorized,.replay=true}); });
    if (!SplitAttention::vectorized_available()) {
        rejects([&] { SplitAttention::storage(s,p); });
        return;
    }
    dense_faults(p);
    auto storage=SplitAttention::storage(s,p);
    check(storage.host_bytes==((32+17)*64+5*64+4*32)*sizeof(float));
    check(!storage.pinned_bytes && !storage.device_bytes && !storage.h2d_bytes);
    Floats k(17*64), v(17*64,0), q(5*64), out(q.size());
    for (size_t r=0;r<5;++r) q[r*64]=8;
    for (size_t t=0;t<17;++t) {
        // Every score is negative. An unmasked padding zero would win over
        // every real key, including the only key in the last panel.
        k[t*64]=-1000.f-float(t);
        v[t*64]=float(t);
    }
    compare(s,p,q,k,v);
    rejects([&] { SplitAttention bad(s,p,k,v,Mask(5*17,1)); });
    auto plan=SplitAttention(s,p,k,v);
    q.back()=nan;
    rejects([&] { plan.run(q,out); });
    q.back()=0;
    plan.run(q,q);
    check(std::isfinite(q.back()) && q[0]>.5f);
    // An underflowing logit can still have a representable contribution
    // after multiplication by a large V. Avoid flushing a visible term.
    std::ranges::fill(k,0);
    std::ranges::fill(v,0);
    q.assign(q.size(),0);
    q[0]=8;
    k[0]=-90.f;
    v[0]=1.e37f;
    compare(s,p,q,k,v);
    SplitAttention numerator(s,p,k,Floats(v.size(),std::numeric_limits<float>::max()));
    rejects<std::overflow_error>([&] { numerator.run(q,out); });
}

void dense(bool gpu) {
    vectorized();
    // Four partial sums lose the unit term before +2^26 and -2^26 cancel.
    const AttentionShape cancellation{.queries=4,.tokens=2,.width=64};
    Floats query(4*64), key(2*64), value(2*64);
    for (size_t i=0;i<query.size();i+=64) query[i]=query[i+1]=query[i+4]=1;
    key[0]=0x1p26f;
    key[1]=-key[0];
    key[4]=value[0]=1;
    if (SplitAttention::vectorized_available())
        compare(cancellation,{.algorithm=Algorithm::vectorized},query,key,value);
    if (gpu)
        for (bool replay:{false,true})
            compare(cancellation,{.tail=Tail::resident,.algorithm=Algorithm::warp,.replay=replay},
                    query,key,value);
    dense_contracts();
    dense_faults({});
    dense_faults({.host_tokens=2});
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2"))
        dense_faults({.algorithm=Algorithm::blocked});
#endif
    if (gpu) {
        dense_faults({.tail=Tail::resident});
        dense_faults({.host_tokens=2,.tail=Tail::resident});
        for (bool replay:{false,true}) {
            dense_faults({.tail=Tail::resident,.algorithm=Algorithm::batched,.replay=replay});
            dense_faults({.tail=Tail::resident,.algorithm=Algorithm::fused,.replay=replay});
            dense_faults({.tail=Tail::resident,.algorithm=Algorithm::warp,.replay=replay});
        }
    }
    std::mt19937 gen(931);
    auto samples=[&](size_t count) {
        Floats values(count);
        for (auto& x:values) x=float(int(gen()%511)-255)/128;
        return values;
    };
    for (const AttentionShape shape : {
        AttentionShape{.queries=32,.tokens=64,.width=64},
        AttentionShape{.batches=2,.query_heads=4,.kv_heads=2,.queries=3,.tokens=127,.width=64},
        AttentionShape{.queries=5,.tokens=128,.width=64},
        AttentionShape{.queries=3,.tokens=1,.width=64},
        AttentionShape{.queries=5,.tokens=32,.width=64},
        AttentionShape{.queries=5,.tokens=33,.width=64},
        AttentionShape{.queries=5,.tokens=65,.width=64},
        AttentionShape{.queries=5,.tokens=96,.width=64},
        AttentionShape{.queries=5,.tokens=97,.width=64},
        AttentionShape{.queries=7,.tokens=63,.width=64}}) {
        const size_t count=shape.batches*shape.query_heads*shape.queries;
        const auto q=samples(count*64), k=samples(shape.batches*shape.kv_heads*shape.tokens*64), v=samples(k.size());
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("avx2")) {
            const AttentionPlacement p{.algorithm=Algorithm::blocked};
            compare(shape,p,q,k,v);
            SplitAttention plan(shape,p,k,v), reference(shape,{},k,v);
            auto got=q, expected=q;
            reference.run(q,expected);
            plan.run(got,got);
            check(expected==got); // includes short blocks and exact head boundaries
            rejects([&] { SplitAttention bad(shape,p,k,v,Mask(count*shape.tokens,1)); });
            auto invalid=q;
            invalid.back()=nan;
            rejects([&] { plan.run(invalid,got); });
        }
#endif
        if (SplitAttention::vectorized_available())
            compare(shape,{.algorithm=Algorithm::vectorized},q,k,v);
        if (gpu) {
            for (auto algorithm:{Algorithm::batched,Algorithm::fused,Algorithm::warp}) {
                const AttentionPlacement p{.tail=Tail::resident,.algorithm=algorithm};
                compare(shape,p,q,k,v);
                rejects([&] { SplitAttention bad(shape,p,k,v,Mask(count*shape.tokens,1)); });
                if (shape.queries==32)
                    compare(shape,{.tail=Tail::resident,.algorithm=algorithm,.replay=true},q,k,v);
            }
        }
    }
    if (gpu)
        compare({.queries=5,.tokens=271,.width=37},{.tail=Tail::resident,.algorithm=Algorithm::batched},
                samples(5*37),samples(271*37),samples(271*37));
}

void validation() {
    const AttentionShape s{.tokens = 3, .width = 2};
    const Floats kv(6, 1), q(2, 0);
    Floats out(2);
    SplitAttention plan(s, {1}, kv, kv);
    rejects([&] { plan.run(kv, out); });
    rejects([&] { plan.run(q, {}); });
    rejects([&] { plan.run(Floats{std::numeric_limits<float>::infinity(), 1}, out); });
    rejects([&] { SplitAttention bad(s, {4}, kv, kv); });
    rejects([&] { SplitAttention bad(s, {1, Tail::streaming}, kv, kv); });
    rejects([&] { SplitAttention bad(s, {}, kv, q); });
    rejects([&] { SplitAttention bad(s, {}, kv, kv, Mask{1, 0}); });
    rejects([&] { SplitAttention bad(s, {}, kv, kv, Mask{1, 2, 0}); });
    rejects([&] { SplitAttention bad(s, {}, Floats(6, nan), kv); });
    rejects([&] { SplitAttention bad(s, {}, kv, Floats(6, nan)); });
    rejects([] { SplitAttention::storage({.query_heads = 3, .kv_heads = 2, .width = 2}, {}); });
    rejects([] { SplitAttention::storage({.width = 0}, {}); });
    rejects([] { SplitAttention::storage({.queries = 2, .width = 2, .causal_start = SIZE_MAX}, {}); });
    rejects<std::length_error>([] {
        SplitAttention::storage({.batches = SIZE_MAX, .query_heads = 4, .width = 2}, {});
    });
    const auto host = SplitAttention::storage(s, {1});
    check(host.host_bytes && !host.h2d_bytes && !host.d2h_bytes && !host.device_bytes);
    rejects<std::length_error>([&] {
        SplitAttention bad(s, {.host_tokens = 1, .budget_bytes = host.host_bytes - 1}, kv, kv);
    });
    const auto resident = SplitAttention::storage(s, {1, Tail::resident});
    check(resident.prepare_h2d_bytes == (2 * 2 * 2 + 2) * sizeof(float));
    check(resident.h2d_bytes == 2 * sizeof(float) && resident.d2h_bytes == 4 * sizeof(float));
    const auto peak = resident.host_bytes + resident.peak_pinned_bytes + resident.device_bytes;
    rejects<std::length_error>([&] {
        SplitAttention bad(s, {1, Tail::resident, 0, peak - 1}, kv, kv);
    });
    const auto stream = SplitAttention::storage(s, {0, Tail::streaming});
    check(stream.h2d_bytes == 14 * sizeof(float) && stream.prepare_h2d_bytes == 3 * sizeof(float));
    check(stream.d2h_bytes == resident.d2h_bytes);
    compare({.width = 2}, {}, {nan, nan}, {}, {});
    SplitAttention overflow({.tokens = 2, .width = 1}, {1}, Floats(2), Floats(2, std::numeric_limits<float>::max()));
    rejects<std::overflow_error>([&] { overflow.run(Floats{1}, std::span(out).first(1)); });
}
} // namespace

int main(int argc, char** argv) try {
    const bool gpu = argc == 2 && std::string_view(argv[1]) == "--gpu";
    if (argc != 1 && !gpu) throw std::invalid_argument("split_attention_test [--gpu]");
    validation();
    dense(gpu);
    masks(Tail::cpu);
    layouts(Tail::cpu);
    long_tail(Tail::cpu);
    if (gpu) {
        masks(Tail::resident);
        layouts(Tail::resident);
        long_tail(Tail::resident);
    }
    std::cout << (gpu ? "CPU + GPU" : "CPU") << " split attention checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
