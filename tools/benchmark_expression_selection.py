#!/usr/bin/env python3
"""Compare initial and repeated preparation in one fresh process per setting."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns

from benchmark_gpu_competition import policy, digest


def collect(n, budget):
    import axon
    import numpy as np
    import _axon_runtime
    rt = axon.Runtime(device="auto", prepare_budget_us=budget)
    rng = np.random.default_rng(7339)
    a, w = [rng.integers(-2, 3, (n, n), dtype=np.int32) for _ in range(2)]
    expected = ((a @ w) @ w).astype("f")
    x, weight = a.astype("f"), w.astype("f")
    doc = dict(schema="axon.expression-selection.v1", n=n, budget=budget, plans=[],
               host=policy.host_conditions(), boot=policy.boot(),
               harness=digest(__file__), helper=digest(_axon_runtime.__file__))
    for step in range(3):
        start = perf_counter_ns()
        plan = rt.prepare(lambda x, w: (x @ w) @ w, x, weight, constants=(1,), expected_calls=1000)
        elapsed = perf_counter_ns()-start
        times = []
        for i in range(1000):
            if i % 2:
                x *= -1
                expected *= -1
            start = perf_counter_ns()
            out = plan(x)
            times.append(perf_counter_ns()-start)
            if not np.array_equal(expected, out):
                raise ValueError((step, i))
        doc["plans"].append(dict(index=step, selection=plan.selection, prepare_ns=elapsed,
                                 times=times, checked=len(times)))
        del plan
    # Access CUDA only after all CPU and GPU decisions have been recorded.
    doc["identity"] = policy.identity(rt.cuda)
    return policy.seal(doc)


def verify(doc):
    check = policy.check
    check(doc["schema"] == "axon.expression-selection.v1" and policy.seal(doc) == doc)
    check(doc["harness"] == digest(__file__) and len(doc["plans"]) == 3)
    check(doc["n"] in (128, 256) and doc["budget"] in (0, 500000))
    rows = []
    for step, row in enumerate(doc["plans"]):
        s = row["selection"]
        check(row["index"] == step and len(row["times"]) == s["expected_calls"] == row["checked"] == 1000)
        check(all(map(policy.positive, row["times"])) and row["prepare_ns"] >= s["prepare_ns"] > 0)
        if s["reason"] == "measured":
            check(0 <= s["cuda_context_ns"] < s["cuda_projected_ns"])
            gpu = s["cuda_projected_ns"] <= .95 * s["cpu_projected_ns"]
            check(s["device"] == ("cuda" if gpu else "cpu"))
        else:
            check(s["device"] == "cpu" and s["reason"] == "time_budget")
        rows.append(dict(n=doc["n"], budget_us=doc["budget"] or 50000, preparation=step+1,
                         device=s["device"], reason=s["reason"],
                         context_ms=s.get("cuda_context_ns", 0)/1e6,
                         prepare_ms=row["prepare_ns"]/1e6, execute_ms=sum(row["times"])/1e6,
                         total_ms=(row["prepare_ns"]+sum(row["times"]))/1e6, checked=row["checked"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", type=int, choices=(128, 256), required=True)
    parser.add_argument("--budget", type=int, choices=(0, 500000), required=True)
    args = parser.parse_args()
    record = collect(args.side, args.budget)
    for item in verify(record):
        print(item)
    with gzip.open(args.output, "xt") as f:
        json.dump(record, f, separators=(",", ":"), allow_nan=False)
