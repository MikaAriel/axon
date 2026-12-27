"""Compare first and second calls on one prepared pipeline per mode, with immediate wait."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import resource
from statistics import median
from time import perf_counter_ns

SHAPES = (128, 256)
BLOCKS = 12
BATCH = 64
SEED = 850712


def orders(run):
    rng = random.Random(SEED + run)
    for n in SHAPES if run % 2 else reversed(SHAPES):
        pairs = [(i % 2, (i // 2) % 2) for i in range(BLOCKS)]
        rng.shuffle(pairs)
        for first in pairs:
            yield n, first


def measure(run):
    import numpy as np
    import axon
    import _axon_gpu as gpu

    rt = axon.Runtime(profile="off")
    rng = np.random.default_rng(SEED + run)
    def matrix(*shape):
        return rng.integers(-3, 4, shape, dtype=np.int8).astype(np.float32)

    def trial(n, first):
        b = matrix(n, n)
        out = np.empty((BATCH, n, n), dtype=np.float32)
        plans = [rt.prepare_gemm_pipeline(n, b, slots=2) for _ in range(2)]
        observations = []
        for lead in first:
            a = matrix(BATCH, n, n)
            expected = a @ b
            for mode in (lead, 1-lead):
                out.fill(np.nan)
                plan = plans[mode]
                before = resource.getrusage(resource.RUSAGE_SELF)
                begin = perf_counter_ns()
                if mode:
                    ticket = plan.submit(a, out=out)
                    submitted = perf_counter_ns()
                    ticket.wait()
                else:
                    plan.execute(a, out=out)
                    submitted = None
                end = perf_counter_ns()
                after = resource.getrusage(resource.RUSAGE_SELF)
                if mode:
                    del ticket
                np.testing.assert_array_equal(out, expected)
                observations.append(dict(mode=mode, elapsed=end-begin,
                                         submit=submitted-begin if mode else None,
                                         minor=after.ru_minflt-before.ru_minflt,
                                         major=after.ru_majflt-before.ru_majflt,
                                         scratch=json.loads(plan.diagnostics())["async_bytes"]))
        return dict(size=n, observations=observations)

    for n in SHAPES:
        trial(n, (0, 1))
    blocks = [trial(n, order) for n, order in orders(run)]
    return dict(run=run, identity=gpu.identity(rt.cuda), libraries=gpu.libraries(),
                boot=gpu.boot(), cpu=sorted(os.sched_getaffinity(0)), numpy=np.__version__,
                batch=BATCH, seed=SEED+run, blocks=blocks)


def summarize(paths):
    rows = defaultdict(list)
    docs = [json.loads(p.read_bytes()) for p in paths]
    if sorted(d["run"] for d in docs) != [1, 2, 3]:
        raise ValueError("expected three processes")
    for doc in docs:
        if any(doc[k] != docs[0][k] for k in ("identity", "libraries", "boot", "cpu", "numpy")):
            raise ValueError("environment changed")
        if doc["batch"] != BATCH or doc["seed"] != SEED + doc["run"]:
            raise ValueError("different protocol")
        for block, (n, first) in zip(doc["blocks"], orders(doc["run"]), strict=True):
            items = block["observations"]
            if block["size"] != n or [r["mode"] for r in items] != [m for x in first for m in (x,1-x)]:
                raise ValueError("unexpected order")
            for i, r in enumerate(items):
                mode = r["mode"]
                if (r["scratch"] != mode*BATCH*n*n*8 or r["elapsed"] <= 0
                        or min(r["minor"], r["major"]) < 0 or
                        not (0 < r["submit"] < r["elapsed"] if mode else r["submit"] is None)):
                    raise ValueError("invalid sample")
                rows[n, i//2, mode].append(r)
    print("side,call,pairs,sync_ms,submit_ms,async_ms,async_wins,sync_minor,async_minor,major_total")
    for n in SHAPES:
        for call in range(2):
            sync, submit = rows[n,call,0], rows[n,call,1]
            def ms(group, key):
                return round(median(r[key] for r in group)/1e6, 4)
            print(n, call+1, len(sync), ms(sync,"elapsed"), ms(submit,"submit"), ms(submit,"elapsed"),
                  sum(b["elapsed"] < a["elapsed"] for a,b in zip(sync,submit,strict=True)),
                  median(r["minor"] for r in sync), median(r["minor"] for r in submit),
                  sum(r["major"] for r in sync+submit), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", type=int, choices=(1,2,3))
    action.add_argument("--summarize", nargs=3, type=Path)
    args = parser.parse_args()
    if args.run:
        print(json.dumps(measure(args.run), separators=(",", ":")))
    else:
        summarize(args.summarize)
