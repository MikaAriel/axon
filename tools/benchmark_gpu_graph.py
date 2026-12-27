"""Repeat a bound two-product graph, with one output check for every timed group."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

from benchmark_gpu_policy import policy


MODES = ("chained_loop", "chained_many", "replay_loop", "replay_many")
SCHEMA = "axon.cuda-bound-graph.v1"


def order(i):
    offset = (i // 2) % 4
    modes = MODES[offset:] + MODES[:offset]
    return modes[::-1] if i % 2 else modes


def measure(device):
    import numpy as np
    import axon
    rt = axon.Runtime(profile="off", cuda_ordinal=device)
    ctx = rt.cuda
    rng = np.random.default_rng(42383)
    calls = 1000
    def sample():
        return rng.integers(-3, 4, size=(128, 128), dtype=np.int8).astype(np.float32)
    weight = sample()
    w, x = ctx.upload(weight), ctx.upload(sample())
    dest = ctx.empty((128, 128), np.float32)
    plans = {}
    setup = {}
    for kind in ("chained", "replay"):
        start = clock()
        plans[kind] = ctx.graph((x, w, w), out=dest, _mode=kind)
        ready = clock()
        plans[kind].execute()
        setup[kind] = dict(prepare_ns=ready-start, first_ns=clock()-ready)
        plans[kind].execute()
    blocks = []
    for i in range(8):
        host = sample()
        x.copy_from(host)
        ref = host @ weight @ weight
        row = []
        for mode in order(i):
            kind, call = mode.split("_")
            plan = plans[kind]
            dest.copy_from(np.full(ref.shape, np.nan, dtype=host.dtype))
            before = json.loads(plan.diagnostics())
            start = clock()
            if call == "loop":
                execute = plan.execute
                for _ in range(calls):
                    execute()
            else:
                plan.execute_many(calls)
            ns = clock() - start
            after = json.loads(plan.diagnostics())
            np.testing.assert_array_equal(dest.to_host(), ref)
            row.append(dict(mode=mode, ns=ns, workspace=after["shared_workspace_per_slot"],
                            chained=after["chained_calls"]-before["chained_calls"],
                            replay=after["replay_calls"]-before["replay_calls"]))
        blocks.append(row)
    return policy.seal(dict(schema=SCHEMA, identity=policy.identity(ctx), boot=policy.boot(),
                            calls=calls, setup=setup, blocks=blocks))


def verify(doc):
    policy.check(doc["schema"] == SCHEMA and doc["fingerprint"] == policy.seal(doc)["fingerprint"])
    policy.check(doc["calls"] == 1000 and len(doc["blocks"]) == 8)
    results = {mode: [] for mode in MODES}
    for index, row in enumerate(doc["blocks"]):
        policy.check(tuple(r["mode"] for r in row) == order(index))
        for obs in row:
            mode = obs["mode"]
            policy.check(obs[mode.split("_")[0]] == doc["calls"] and obs["workspace"] == 4*1024**2
                         and obs["chained"]+obs["replay"] == doc["calls"] and policy.positive(obs["ns"]))
            results[mode].append(obs["ns"])
    return {mode: median(ns) for mode, ns in results.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(json.loads(args.verify.read_bytes()))))
    else:
        result = measure(args.device)
        verify(result)
        print(json.dumps(result))
