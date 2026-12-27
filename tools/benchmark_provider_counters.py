#!/usr/bin/env python3
"""Counter comparison for an explicitly chosen bare-metal core, one BLAS thread."""
import argparse
import json
import os
from time import perf_counter_ns

from benchmark_python import get_environment, inputs, provider_identity


def run(args):
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("CPU is outside the caller's allowed set")
    os.sched_setaffinity(0, {args.cpu})
    if any(os.environ.get(name) != "1" for name in
           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")):
        raise ValueError("set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1")
    import axon
    import numpy as np
    rows, plans = [], []
    for bits in (32, 64):
        for m, k, n in [(256, 3, 1), (128, 128, 127), (128, 128, 128), (128, 128, 129)]:
            sample = argparse.Namespace(precision=bits, batch=1, rows=m, cols=n, k=k, seed=20261227)
            a, b, out, expected = inputs(np, sample)
            a, out, expected = a[0], out[0], expected[0]
            paths = {}
            for name in ("axon", "openblas", "onemkl", "tuned"):
                tuned = name == "tuned"
                start = perf_counter_ns()
                runtime = axon.Runtime(calibrate=tuned, tune_kernels=tuned)
                plan = runtime.prepare_matmul(a, b, out, method="prepared", expected_calls=1000,
                                              provider="auto" if tuned else name)
                setup = perf_counter_ns() - start
                if not tuned and plan.provider != name:
                    raise RuntimeError("requested provider missing")
                np.testing.assert_array_equal(plan.execute(), expected)
                paths[name] = (len(plans), plan)
                plans.append(dict(precision=bits, shape=[m, k, n], request=name, setup_ns=setup,
                                  provider=plan.provider, kernel=plan.kernel, identity=provider_identity(plan)))
            for repeat in range(6 if args.collect else 1):
                for index, plan in (reversed(paths.values()) if repeat % 2 else paths.values()):
                    out.fill(np.nan)
                    if args.collect:
                        result = plan.counters(50000 if n == 1 else 128)
                        if any(e["scaled"] is None for e in result["events"].values()):
                            raise RuntimeError("incomplete counters, no substitution with zero")
                        rows.append(dict(repeat=repeat, plan=index, **result))
                    else:
                        plan.execute()
                    np.testing.assert_array_equal(out, expected)
    return dict(schema="axon.provider-counters.v1", cpu=args.cpu, conditions=get_environment(axon, np),
                plans=plans, measurements=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--collect", action="store_true", help="read CPU performance counters")
    print(json.dumps(run(parser.parse_args()), allow_nan=False, separators=(",", ":")))
