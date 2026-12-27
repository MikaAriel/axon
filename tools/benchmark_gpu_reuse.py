#!/usr/bin/env python3
"""Measure resident plan reuse with fixed kernels. This tool never publishes runtime rules.

python3 tools/benchmark_gpu_reuse.py confirmed.json --limit 2 > reuse.json
python3 tools/benchmark_gpu_reuse.py --verify reuse.json

Timed groups include one native plan binding and N synchronous executions. Input
copies, output verification, warm-up and policy loading are outside these groups.
The optional one-time load charge is a counterfactual, not another measurement.
"""
import argparse
from itertools import zip_longest
import json
import math
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns as clock

from benchmark_gpu_policy import check_output, inputs, policy, prepare, summarize

SCHEMA = "axon.cuda-reuse.v1"
COUNTS = (1, 10, 100, 1000)
DEFAULT_OPS = ("transpose", "masked_pool")


def choose(rules, ops, limit):
    """Prefer inexpensive FP32 shapes, round-robin over requested operations."""
    buckets = [sorted(key for key in rules if key[0] == op and key[-1] == COUNTS[-1])
               for op in dict.fromkeys(ops)]
    return [key for row in zip_longest(*buckets) for key in row if key][:limit]


def schedule(seed, key, count, pairs):
    order = [0, 1] * (pairs // 2)
    random.Random(policy.digest([seed, key, count])).shuffle(order)
    return order


def crossing(setup, per_call, extra):
    """First strictly faster integer under T(N) = setup + N * per_call.

    Report only a sustained advantage within the measured range. A modeled
    crossover never promotes any unmeasured count.
    """
    saving = per_call[0] - per_call[1]
    if saving <= 0:
        return None
    n = max(1, math.floor((setup[1] + extra - setup[0]) / saving) + 1)
    return n if n <= COUNTS[-1] else None


def point(rows, count, pairs, order, load_ns):
    policy.check(len(rows) == pairs)
    sides = [[], []]
    for group, first in zip(rows, order):
        policy.check(group["first"] == first and len(group["times"]) == 2)
        for t, (setup, total, samples) in enumerate(group["times"]):
            policy.check(policy.positive(setup) and policy.positive(total) and
                         len(samples) == count and all(map(policy.positive, samples))
                         and setup + sum(samples) <= total)
            sides[t].append(summarize(setup, total, samples))
    def mid(field):
        return [median(r[field] for r in side) for side in sides]
    prep, total = mid("prepare_ns"), mid("total_ns")
    per_call = [median((r["total_ns"]-r["prepare_ns"])/count for r in side) for side in sides]
    wins = sum(b["total_ns"] < a["total_ns"] for a, b in zip(*sides))
    p99 = mid("p99_ns") if count >= 1000 else None
    over = [sum(r["over_ms"] for r in side) for side in sides]
    speed = wins * 6 >= 5 * pairs and total[1] <= .90 * total[0]
    passes = speed and p99 is not None and p99[1] <= 1.05 * p99[0] and over[1] <= over[0]
    return dict(calls=count, prepare_ns=prep, per_call_ns=per_call, total_ns=total,
                ratio=total[1]/total[0], modeled_ratio_with_load=(total[1]+load_ns)/total[0],
                wins=wins, p99_ns=p99, over_ms=over, speed_pass=bool(speed),
                verdict=("diagnostic" if p99 is None else "candidate" if passes else "baseline"))


def model(last, load_ns):
    setup, per_call = last["prepare_ns"], last["per_call_ns"]
    return dict(binding_only=crossing(setup, per_call, 0),
                with_one_load=crossing(setup, per_call, load_ns))


def counts(prediction):
    return sorted(set(COUNTS).union(n for n in prediction.values() if n is not None))


def analyze(raw, key, seed, pairs, load_ns):
    def summarize_count(n):
        return point(raw[str(n)], n, pairs, schedule(seed, key, n, pairs), load_ns)
    prediction = model(summarize_count(1000), load_ns)
    measured = counts(prediction)
    policy.check(set(raw) == {str(n) for n in measured})
    curve = [summarize_count(n) for n in measured]
    return dict(predicted_first_faster=prediction, curve=curve,
                recommended_exact_counts=[r["calls"] for r in curve if r["verdict"] == "candidate"])


def measure_case(ctx, key, decision, seed, pairs, load_ns):
    import numpy as np
    op, bits, m, k, n, _ = key
    flag = policy.flags_for(op, decision)
    policy.check_flags(op, flag)
    kernel = policy.kernel_name(op, flag)
    rng = np.random.default_rng(seed)
    host, ref = inputs(op, bits, m, k, n, rng)
    args = [ctx.upload(x) for x in host]
    dest = ctx.empty(ref.shape, host[0].dtype)
    sentinel = np.full(ref.shape, np.nan, dtype=host[0].dtype)
    del host

    def timed(t, calls):
        dest.copy_from(sentinel)
        if op == "gemv":
            prev = json.loads(ctx.diagnostics())["cuda"]["l2_windows"]
        samples = [0] * calls
        start = clock()
        plan = prepare(ctx, op, args, dest, flag if t else 0)
        setup = clock() - start
        run = plan.execute
        for j in range(calls):
            before = clock()
            run()
            samples[j] = clock() - before
        total = clock() - start
        check_output(op, bits, plan, ref)
        info = json.loads(plan.diagnostics())
        if op == "gemv":
            policy.check(json.loads(ctx.diagnostics())["cuda"]["l2_windows"] - prev == t*calls)
        elif op == "gemm":
            gemm = info["gemm"]
            policy.check(gemm["backend"] == (kernel if t else "cublas"))
            if t:
                policy.check((gemm["algorithm"], gemm["workspace_bytes"]) == decision[:2])
                if len(decision) == 5:
                    policy.check(policy.lt_signature(gemm) == decision[4])
        else:
            policy.check(info["operator_kernels"] == [kernel if t else op])
        return [setup, total, samples]

    for side in (0, 1):
        timed(side, 1)
    raw = {}
    pending = list(COUNTS)
    while pending:
        count = pending.pop(0)
        rows = raw[str(count)] = []
        order = schedule(seed, key, count, pairs)
        for first in order:
            host, ref = inputs(op, bits, m, k, n, rng)
            for array, value in zip(args, host):
                array.copy_from(value)
            times = [None, None]
            for t in (first, 1-first):
                times[t] = timed(t, count)
            rows.append(dict(first=first, times=times))
        if count == 1000:
            prediction = model(point(rows, count, pairs, order, load_ns), load_ns)
            pending.extend(c for c in counts(prediction) if c not in COUNTS)
    return dict(key=list(key), flags=flag, kernel=kernel, decision=decision, raw=raw,
                **analyze(raw, key, seed, pairs, load_ns))


def collect(args):
    import axon
    ctx = axon.Runtime(profile="off", cuda_ordinal=args.device).cuda
    start = clock()
    rules, scope = policy.load(args.path, ctx, True)
    load_ns = clock() - start
    if scope not in ("local", "reviewed"):
        raise ValueError(f"profile unavailable ({scope})")
    source = json.loads(args.path.read_bytes())
    policy.check(source["fingerprint"] == policy.seal(source)["fingerprint"])
    policy.check(all(t["seed"] != args.seed for r in source.get("runs", []) for t in r["trials"]))
    keys = choose(rules, args.ops, args.limit)
    if not keys:
        raise ValueError("no selected 1000-call rule for these operations")
    cases = [measure_case(ctx, key, rules[key], args.seed, args.pairs, load_ns) for key in keys]
    return policy.seal(dict(schema=SCHEMA, profile=source["fingerprint"], scope=scope,
                            identity=policy.identity(ctx), seed=args.seed, pairs=args.pairs,
                            load_ns=load_ns, cases=cases))


def verify(doc):
    """Recompute timing and decision summaries offline. Does not rerun kernels."""
    policy.check(doc["schema"] == SCHEMA and doc["fingerprint"] == policy.seal(doc)["fingerprint"])
    policy.check(policy.valid_digest(doc["profile"]) and doc["scope"] in ("local", "reviewed"))
    seed, pairs, load_ns = doc["seed"], doc["pairs"], doc["load_ns"]
    policy.check(policy.positive(seed) and policy.positive(load_ns) and pairs in range(6, 31, 2))
    seen, calls = set(), 0
    for case in doc["cases"]:
        key = tuple(case["key"])
        policy.check_key(key)
        policy.check(key[-1] == 1000 and key not in seen)
        seen.add(key)
        flag = policy.flags_for(key[0], case["decision"])
        policy.check_flags(key[0], flag)
        policy.check(case["flags"] == flag and case["kernel"] == policy.kernel_name(key[0], flag))
        computed = analyze(case["raw"], key, seed, pairs, load_ns)
        policy.check(all(case[k] == v for k, v in computed.items()))
        calls += 2 * pairs * sum(r["calls"] for r in computed["curve"])
    policy.check(calls > 0)
    return dict(cases=len(seen), timed_calls=calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="validated GPU policy, or a reuse result for --verify")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--ops", nargs="+", choices=tuple(policy.FLAGS), default=DEFAULT_OPS)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=402913)
    parser.add_argument("--pairs", type=int, choices=range(6, 31, 2), default=6)
    parser.add_argument("--limit", type=int, choices=range(1, 33), default=2)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(json.loads(args.path.read_bytes()))))
    else:
        result = collect(args)
        verify(result)
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
