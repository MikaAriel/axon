#!/usr/bin/env python3
"""Compare resident X @ W.T + bias with fixed and changing weights.

Timing includes synchronous preparation (including W.T for fixed weights)
and every plan.execute. Resident uploads, poisoning and readback are untimed.
Small integer inputs give an exact reference for both IEEE precisions.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

from benchmark_gpu_policy import policy

SHAPES = ((1, 127, 65), (37, 113, 83), (128, 128, 128), (256, 256, 256))
KEYS = [[bits, m, k, n, kind] for bits in (32, 64) for m, k, n in SHAPES
        for kind in ("fixed", "changing")]
MODES = ("materialized", "folded", "bias")
SCHEMA = "axon.cuda-linear.v1"


def order(block):
    start = block % 3
    modes = MODES[start:] + MODES[:start]
    return modes[::-1] if block % 2 else modes


def measure(rt, key, blocks, calls):
    import numpy as np
    ctx = rt.cuda
    bits, m, k, n, kind = key
    dtype = np.float32 if bits == 32 else np.float64
    x, w, bias, out, wt = [ctx.empty(shape, dtype) for shape in
                           ((m, k), (n, k), (1, n), (m, n), (k, n))]
    poison = np.full((m, n), np.nan, dtype=dtype)
    rows = []
    for block in range(-1, blocks):  # one untimed warm-up trial per mode
        rng = np.random.default_rng(45201 + block)

        def matrix(shape):
            return rng.integers(-3, 4, size=shape, dtype=np.int8).astype(dtype)

        a, b = matrix((m, k)), matrix((1, n))
        x.copy_from(a)
        bias.copy_from(b)
        trials = 1 if block < 0 else calls
        weights = [matrix((n, k)) for _ in range(1 if kind == "fixed" else trials)]
        refs = [a @ weight.T + b for weight in weights]
        for mode in order(block):
            w.copy_from(weights[0])
            start = clock()
            if mode == "materialized" and kind == "fixed":
                transpose = ctx._prepare_row("transpose", w, out=wt, _flags=2)
                transpose.execute()
                plan = ctx._prepare_linear(x, wt, bias, out=out, _pretransposed=True)
            elif mode == "materialized":
                plan = ctx._prepare_linear(x, w, bias, out=out, _flags=2)
            else:
                plan = rt.prepare_linear(x, w, bias, out=out, expected_calls=trials,
                                         fuse_bias=mode == "bias")
            setup = clock() - start
            if mode == "materialized" and kind == "fixed":
                np.testing.assert_array_equal(wt.to_host(), weights[0].T)
                del transpose
            times, digest = [], hashlib.sha256()
            for trial in range(trials):
                index = trial if kind == "changing" else 0
                if index:
                    w.copy_from(weights[index])
                out.copy_from(poison)
                start = clock()
                plan.execute()
                times.append(clock() - start)
                result = out.to_host()
                np.testing.assert_array_equal(result, refs[index])
                digest.update(result.tobytes())
            meta = json.loads(plan.diagnostics())
            del plan
            if block >= 0:
                rows.append(dict(mode=mode, block=block, prepare_ns=setup, times_ns=times,
                                 total_ns=setup + sum(times), sha256=digest.hexdigest(),
                                 kernels=meta["operator_kernels"], removed=meta["removed_transposes"],
                                 fused=meta["fused_biases"], algorithms=meta["linear_algorithms"]))
    return dict(key=key, rows=rows)


def limits(blocks, calls):
    policy.check(policy.positive(blocks) and blocks <= 64 and policy.positive(calls) and calls <= 128)


def verify(doc):
    check = policy.check
    check(doc["schema"] == SCHEMA and doc == policy.seal(doc))
    blocks, calls = doc["blocks"], doc["calls"]
    limits(blocks, calls)
    check([c["key"] for c in doc["cases"]] == KEYS)
    summary = []
    for case in doc["cases"]:
        key, rows = case["key"], case["rows"]
        check(len(rows) == blocks * 3)
        for block in range(blocks):
            paired = rows[3 * block:3 * block + 3]
            check(len({r["sha256"] for r in paired}) == 1 and
                  len(bytes.fromhex(paired[0]["sha256"])) == 32)
            for mode, row in zip(order(block), paired):
                check(row["block"] == block and row["mode"] == mode)
                check(len(row["times_ns"]) == calls and all(map(policy.positive, row["times_ns"])))
                check(policy.positive(row["prepare_ns"]) and
                      row["total_ns"] == row["prepare_ns"] + sum(row["times_ns"]))
                check(row["removed"] == int(mode != "materialized"))
                check(row["fused"] in (0, int(mode == "bias")) and
                      len(row["algorithms"]) == row["fused"])
                kernels = ["strided_batched", "add_bias"]
                if mode == "materialized" and key[-1] == "changing":
                    kernels.insert(0, "transpose_tiled")
                check(row["kernels"] == (["cublaslt_bias"] if row["fused"] else kernels))
        totals = {mode: median(r["total_ns"] for r in rows if r["mode"] == mode) for mode in MODES}
        summary.append(dict(key=key, median_total_ns=totals, fused_blocks=sum(r["fused"] for r in rows)))
    return dict(checked=len(KEYS) * 3 * blocks * calls, cases=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(json.loads(args.verify.read_text()))))
        return
    limits(args.blocks, args.calls)
    import axon
    rt = axon.Runtime(profile="off")
    cases = [measure(rt, key, args.blocks, args.calls) for key in KEYS]
    doc = policy.seal(dict(schema=SCHEMA, blocks=args.blocks, calls=args.calls, cases=cases,
                           identity=policy.identity(rt.cuda), libraries=policy.libraries(),
                           boot=policy.boot(), host=policy.host_conditions()))
    verify(doc)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
