"""Warm CUDA context, varying rule-cache state. Time public plan preparation only."""
import argparse
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

from benchmark_gpu_policy import policy, inputs, public_plan, check_output

MODES = ("full", "compact", "decoded", "bound")
SCHEMA = "axon.cuda-preparation.v1"


def schedule(seed):
    rng = random.Random(seed)
    return [rng.sample(MODES, len(MODES)) for _ in range(32)]


def measure(full, execution, process, device):
    import axon
    import numpy as np
    source = json.loads(full.read_bytes())
    table = json.loads(execution.read_bytes())
    policy.check(policy.compile_policy(source) == table)
    original = axon.Runtime(gpu_profile=full, cuda_ordinal=device)
    compact = axon.Runtime(gpu_profile=execution, cuda_ordinal=device)
    rules = policy.unpack_policy(table, True)
    for path, rt in ((full, original), (execution, compact)):
        policy.check(policy.load(path, rt.cuda, True) == (rules, source["scope"]))
    key = next((k for k in rules if k[:4] == ("transpose", 32, 1024, 1024)), None)
    if not key:
        raise ValueError("no confirmed FP32 1024² transpose rule")
    op, bits, m, k, n, count = key
    arrays, ref = inputs(op, bits, m, k, n, np.random.default_rng(14200 + process))
    def buffers(rt):
        return [rt.cuda.upload(x) for x in arrays], rt.cuda.empty(ref.shape, arrays[0].dtype)
    slots = {rt: buffers(rt) for rt in (original, compact)}
    rows = []
    for block, order in enumerate(schedule(process)):
        row = []
        for mode in order:
            rt = original if mode == "full" else compact
            args, dest = slots[rt]
            if mode == "compact":
                policy._compact.cache_clear()
            elif mode in ("decoded", "bound"):
                policy.select(rt, rt.cuda, op, args[0], n, count)
            if mode != "bound":
                rt.clear_cache()
            dest.copy_from(np.full(ref.shape, np.nan, dtype=arrays[0].dtype))
            t0 = perf_counter_ns()
            plan = public_plan(rt, op, args, dest, count)
            ns = perf_counter_ns() - t0
            policy.check(rt.last_selection["kernel"] == "transpose_tiled")
            plan.execute()
            check_output(op, bits, plan, ref)
            del plan
            row.append([mode, ns])
        if block >= 2:
            rows.append(row)
    return policy.seal(dict(schema=SCHEMA, source=source["fingerprint"], execution=table["fingerprint"],
                            key=key, process=process, rows=rows))


def verify(docs):
    seen = set()
    timings = {m: [] for m in MODES}
    policy.check(bool(docs))
    for doc in docs:
        seed = doc["process"]
        policy.check(doc["schema"] == SCHEMA and doc["fingerprint"] == policy.seal(doc)["fingerprint"]
                     and doc["source"] == docs[0]["source"] and doc["execution"] == docs[0]["execution"]
                     and doc["key"] == docs[0]["key"] and len(doc["rows"]) == 30 and seed not in seen)
        seen.add(seed)
        for row, order in zip(doc["rows"], schedule(seed)[2:]):
            policy.check([x[0] for x in row] == order and all(policy.positive(v) for _, v in row))
        for mode in MODES:
            timings[mode].append(median(dict(row)[mode] for row in doc["rows"]))
    return {k: median(v) for k, v in timings.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--process", type=int, default=1)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("files", nargs="+", type=Path)
    args = cli.parse_args()
    if args.verify:
        print(json.dumps(verify([json.loads(p.read_bytes()) for p in args.files])))
    else:
        if len(args.files) != 2:
            cli.error("provide the full record and compact execution file")
        print(json.dumps(measure(*args.files, args.process, args.device)))
