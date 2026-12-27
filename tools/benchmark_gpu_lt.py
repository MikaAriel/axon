"""Offline cuBLASLt candidate selection for the resident GPU benchmark.

Use a dedicated benchmark context and exactly representable GEMM inputs.
Each trial binds one candidate at a time to keep device memory bounded.
The selection is a proposal for later out-of-sample validation.
"""
import json
from statistics import median
from time import perf_counter_ns as clock


_LT = 4
_FIXED = 1 << 20
_BUDGET_MIB = (4, 0, 1, 4, 16, 32)


def tune(ctx, args, out, reference, *, budgets=(0,), samples=8, rounds=3):
    """Compare synchronized per-call times, excluding plan setup from ranking.

    The default budget is 4 MiB. Codes 1..5 request 0, 1, 4, 16 or 32 MiB.
    `out` is an exemplar only. Never overwrite the caller's output while
    probing algorithms. An error after submission aborts the tuning run.
    """
    import numpy as np
    from _axon_gpu import workspace_exhausted
    started = clock()
    budgets = tuple(budgets)
    if (not budgets or len(budgets) > len(_BUDGET_MIB) or len(set(budgets)) != len(budgets)
            or not all(type(x) is int and 0 <= x < len(_BUDGET_MIB) for x in budgets)
            or type(samples) is not int or not 1 <= samples <= 1000
            or type(rounds) is not int or not 1 <= rounds <= 100):
        raise ValueError("invalid Lt search settings")
    if (len(args) != 2 or args[1].shape[1] <= 1 or out.shape != reference.shape
            or out.dtype != reference.dtype or not np.isfinite(reference).all()):
        raise ValueError("expected a finite resident GEMM reference")
    dest = ctx.empty(out.shape, out.dtype)
    reset = np.full(out.shape, np.nan, dtype=out.dtype)
    records = []
    seen = {}

    def run(record, first):
        flags = record["flags"]
        before = clock()
        try:
            plan = ctx.prepare_matmul(*args, out=dest, _flags=flags)
        except (MemoryError, RuntimeError) as error:
            if not flags or not workspace_exhausted(error):
                raise
            record["status"] = "insufficient_memory"
            return
        record["prepare_ns"].append(clock() - before)
        info = json.loads(plan.diagnostics())["gemm"]
        if first:
            record["choice"] = info
        elif info != record["choice"]:
            record["status"] = "changed"
            return
        if not flags:
            if info["backend"] != "cublas":
                raise ValueError("unexpected GEMM baseline")
        elif info["backend"] != "cublaslt":
            record["status"] = "unavailable"
            return
        elif flags != _LT:
            budget, slot = (flags >> 16) & 7, (flags >> 8) & 255
            if (info["slot"] != slot or not info["config_key"] or info["reason"] != "indexed"
                    or info["budget_bytes"] != _BUDGET_MIB[budget] * 1024**2
                    or info["workspace_bytes"] > info["budget_bytes"]):
                raise ValueError("candidate identity or memory budget changed")
            # Different heuristic lists can contain the same algorithm.
            # Test each unique binding once, preferring scalar alignment.
            key = (info["config_key"], info["workspace_bytes"])
            if first and key in seen:
                record.update(status="duplicate", duplicate_of=seen[key])
                return
            seen[key] = flags
        dest.copy_from(reset)
        execute = plan.execute
        execute()  # warm-up
        np.testing.assert_array_equal(plan.out.to_host(), reference)
        dest.copy_from(reset)
        times = []
        for _ in range(samples):
            before = clock()
            execute()
            times.append(clock() - before)
        np.testing.assert_array_equal(plan.out.to_host(), reference)
        record["times_ns"].append(times)
        record["status"] = "valid"

    def probe(flags):
        record = dict(flags=flags, prepare_ns=[], times_ns=[])
        records.append(record)
        run(record, True)
        return record

    baseline = probe(0)
    heuristic = probe(_LT)
    for fixed in (0, _FIXED):
        for code in sorted(budgets, key=_BUDGET_MIB.__getitem__):
            for slot in range(1, 9):
                record = probe(_LT | (slot << 8) | (code << 16) | fixed)
                if slot >= record.get("choice", {}).get("candidates", 8):
                    break
    # Reverse order on alternating rounds, rebinding and verifying identity
    # each time. No two candidate plans have to coexist.
    for i in range(1, rounds):
        for record in reversed(records) if i % 2 else records:
            if record["status"] == "valid":
                run(record, False)
    for record in records:
        if record["status"] == "valid":
            record["median_ns"] = round(median(median(t) for t in record["times_ns"]))
    available = [r for r in records[2:] if r["status"] == "valid"]
    best = min(available, default=baseline, key=lambda r: r["median_ns"])
    return dict(flags=best["flags"], choice=best["choice"], candidates=records,
                baseline_ns=baseline["median_ns"], heuristic_ns=heuristic.get("median_ns"),
                best_ns=best["median_ns"], tune_ns=clock() - started)
