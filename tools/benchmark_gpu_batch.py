#!/usr/bin/env python3
"""Compare FP32 host batches with fixed B. Every output is checked before reuse."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

MODES = ("sequential", "sync1", "sync2", "async2")
SCHEMA = "axon.cuda-gemm-batch.v1"


def order(block):
    # Rotate starting positions and reverse paired blocks.
    index = (block // 2) % len(MODES)
    row = MODES[index:] + MODES[:index]
    return row[::-1] if block % 2 else row


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def one(rt, mode, a, b, out, reference):
    import numpy as np
    slots = 1 if mode in ("sequential", "sync1") else 2
    frames = [(a[i:i+1], out[i:i+1]) for i in range(len(a))] if mode == "sequential" else ()
    out.fill(np.nan)
    submit_ns = None
    start = clock()
    plan = rt.prepare_gemm_pipeline(a.shape[1], b, slots=slots)
    ready = clock()
    if mode == "sequential":
        for x, y in frames:
            plan.execute(x, out=y)
    elif mode == "async2":
        ticket = plan.submit(a, out=out)
        submit_ns = clock() - ready
        ticket.wait()
        del ticket
    else:
        plan.execute(a, out=out)
    finished = clock()
    memory = json.loads(plan.diagnostics())
    release = clock()
    del plan
    release_ns = clock() - release
    np.testing.assert_array_equal(out, reference)
    return dict(mode=mode, prepare_ns=ready-start, run_ns=finished-ready, submit_ns=submit_ns,
                release_ns=release_ns, total_ns=finished-start+release_ns, memory=memory,
                verified_elements=int(out.size), output_sha256=hashlib.sha256(out).hexdigest())


def summarize(data):
    if data["schema"] != SCHEMA:
        raise ValueError("unknown format")
    m, k, n = data["shape"]
    count = data["batch"]
    blocks = data["blocks"]
    if not (len(blocks) == data["block_count"] and count > 0 and blocks and min(m, k, n) > 0):
        raise ValueError("invalid dimensions or sample count")
    by_mode = {mode: [] for mode in MODES}
    for i, block in enumerate(blocks):
        if tuple(row["mode"] for row in block) != order(i) or len({r["output_sha256"] for r in block}) != 1:
            raise ValueError("different order or output in a block")
        for row in block:
            mode = row["mode"]
            memory = row["memory"]
            parts = [row[field] for field in ("prepare_ns", "run_ns", "release_ns")]
            slots = 1 if mode in ("sequential", "sync1") else 2
            expected = count * m * (k+n) * 4 if mode == "async2" else 0
            if (row["verified_elements"] != count * m * n or min(parts) <= 0 or
                    sum(parts) != row["total_ns"] or memory["slots"] != slots or
                    memory["async_bytes"] != expected or
                    memory["reserved_budget_bytes"] != memory["peak_bytes"] + expected or
                    (mode == "async2" and not 0 < row["submit_ns"] <= row["run_ns"]) or
                    (mode != "async2" and row["submit_ns"] is not None)):
                raise ValueError("invalid batch timings or memory counters")
            by_mode[mode].append(row)
    result = {}
    for mode, rows in by_mode.items():
        run = median(r["run_ns"] for r in rows)
        total = median(r["total_ns"] for r in rows)
        result[mode] = dict(
            median_prepare_ns=median(r["prepare_ns"] for r in rows),
            median_run_ns=run, median_total_ns=total,
            amortized_run_ns_per_matrix=run/count,
            matrices_per_second=count*1e9/run,
            total_matrices_per_second=count*1e9/total,
            paired_total_wins_vs_sync1=sum(x["total_ns"] < y["total_ns"]
                                            for x, y in zip(rows, by_mode["sync1"])),
            reserved_budget_bytes=max(r["memory"]["reserved_budget_bytes"] for r in rows))
    return result


def measure(args):
    import numpy as np
    import axon
    import _axon_gpu as policy
    m, k, n = args.shape
    if (min(m, k, n, args.batch, args.blocks) <= 0 or k > (2**24)//9 or
            args.device < 0 or args.seed < 0):
        raise ValueError("invalid dimensions, device or seed")
    rt = axon.Runtime(profile="off", cuda_ordinal=args.device)
    rng = np.random.default_rng(args.seed)
    def inputs():
        def matrix(*shape):
            return rng.integers(-3, 4, size=shape, dtype=np.int8).astype(np.float32)
        a, b = matrix(args.batch, m, k), matrix(k, n)
        return a, b, np.empty((args.batch, m, n), dtype=np.float32), a @ b
    warm = inputs()
    for mode in MODES:
        one(rt, mode, *warm)
    del warm
    blocks = []
    for i in range(args.blocks):
        arrays = inputs()
        blocks.append([one(rt, mode, *arrays) for mode in order(i)])
        del arrays
    data = dict(schema=SCHEMA, shape=args.shape, seed=args.seed, batch=args.batch,
                block_count=args.blocks, blocks=blocks, identity=policy.identity(rt.cuda),
                boot=policy.boot(), libraries=policy.libraries(), numpy=np.__version__,
                scope="FP32 changing host inputs, fixed weights per block, all results on host. "
                      "One new plan per mode/block. Warm runtime. Async waits immediately. "
                      "Output allocation, verification, diagnostics and runtime startup excluded.")
    data["summary"] = summarize(data)
    return dict(data, fingerprint=digest(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs=3, type=int, default=[128]*3, metavar=("M", "K", "N"))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--verify", type=Path, help="Recompute a stored summary offline")
    args = parser.parse_args()
    if args.verify:
        data = json.loads(args.verify.read_bytes())
        fingerprint = data.pop("fingerprint")
        if digest(data) != fingerprint or summarize(data) != data["summary"]:
            parser.error("batch record did not match")
        print(json.dumps(data["summary"], indent=2))
    else:
        print(json.dumps(measure(args), indent=2))


if __name__ == "__main__":
    main()
