#!/usr/bin/env python3
"""Time fresh, rebound and repeated host matmul. Run each configuration in a fresh process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns as now, thread_time_ns

from benchmark_python import fingerprint, get_environment, inputs
from benchmark_python_workloads import percentiles, require

FIELDS = ("calibration_action", "calibration_revision", "calibration_ordinal", "calibration_rounds",
          "calibration_ns", "numeric_plan_reused", "workspace_bytes", "h2d_bytes", "d2h_bytes",
          "host_copy_bytes", "d2d_bytes", "mapped_bytes")


def measure(args):
    require(args.cpu in os.sched_getaffinity(0), "CPU outside allowed affinity")
    require(0 <= args.ordinal < 2**31 and (not args.legacy or args.ordinal == 0),
            "the old extension only supports ordinal zero")
    require(1 <= args.calls <= 65536 and 1 <= args.size <= 1024, "invalid sample size")
    os.sched_setaffinity(0, {args.cpu})
    import axon
    import numpy as np
    target = args.path if args.path in ("cuda", "auto") else "cpu"
    provider = None if args.path in ("cuda", "auto", "cpu") else args.path
    options = {} if args.legacy else dict(cuda_ordinal=args.ordinal, tune_rounds=7)
    arrays = []
    for seed in (20261227, 20261228):
        sample = argparse.Namespace(batch=1, precision=args.precision, rows=args.size, cols=args.size,
                                    k=args.size, seed=seed)
        a, b, out, ref = inputs(np, sample)
        out.fill(np.nan)
        arrays.append((a[0], b, out[0], ref[0]))
    rows = []
    start = now()
    rt = axon.Runtime(device=target, **options)
    create = now() - start
    for phase, (a, b, out, ref) in zip(("fresh", "rebind"), arrays):
        cpu_start = thread_time_ns()
        start = now()
        plan = rt.prepare_matmul(a, b, out, expected_calls=args.calls, provider=provider)
        ready = now()
        samples = []
        for i in range(args.calls):
            # Make stale input reuse observable without packing the whole array.
            a[0, 0] = i % 7
            t = now()
            result = plan.execute()
            samples.append(now() - t)
        elapsed = now() - start
        cpu = thread_time_ns() - cpu_start
        require(result is out and (target == "auto" or plan.device == target), "unexpected output or device")
        ref[0] = np.einsum("k,kn->n", a[0], b, dtype=np.float64)
        np.testing.assert_array_equal(result, ref)
        info = json.loads(plan.diagnostics())
        if target == "auto":
            require(info["expected_calls"] == args.calls and info["calibration_rounds"] == 7,
                    "mismatched comparison")
            if not args.legacy:
                require(info["calibration_ordinal"] == args.ordinal and
                        info["calibration_action"] == ("measured" if phase == "fresh" else "reused") and
                        plan.cache_hit == (phase == "rebind"), "unexpected cache or device")
        if target in ("auto", "cuda"):
            cuda = plan.device == "cuda"
            volume = args.calls * out.nbytes if cuda else 0
            require(info["device"] == (args.ordinal if cuda else -1) and info["calls"] == args.calls and
                    info["h2d_bytes"] == volume * 2 and info["d2h_bytes"] == volume and
                    info["host_copy_bytes"] == volume * 3, "transfer mismatch")
        row = dict(phase=phase, actual=plan.device, provider=plan.provider, kernel=plan.kernel,
                   plan={key: info[key] for key in FIELDS if key in info}, thread_cpu_ns=cpu,
                   prepare_ns=ready - start, first_ns=samples[0], remaining_ns=sum(samples[1:]),
                   total_ns=elapsed + (create if phase == "fresh" else 0),
                   misses_1ms=sum(v > 1_000_000 for v in samples), latency_ns=percentiles(samples))
        t = now()
        del plan
        row["release_ns"] = now() - t
        rows.append(row)
    t = now()
    del rt
    release = now() - t
    doc = dict(schema="axon.device-reuse.v1", arguments=vars(args), measured=rows,
               create_ns=create, destroy_ns=release, environment=get_environment(axon, np),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    doc["fingerprint"] = fingerprint(doc)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--ordinal", type=int, default=0)
    parser.add_argument("--path", choices=("cpu", "cuda", "auto", "openblas", "onemkl"), required=True)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--calls", type=int, required=True)
    parser.add_argument("--precision", type=int, choices=(32, 64), default=32)
    parser.add_argument("--legacy", action="store_true", help="run the previous binding on ordinal 0")
    print(json.dumps(measure(parser.parse_args()), allow_nan=False, separators=(",", ":")))
