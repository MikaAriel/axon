"""Profile preparation diagnostic. Run once per fresh process on a matching GPU."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

DEFAULT = Path(__file__).resolve().parents[1] / "gpu-policy-20261227" / "v100" / "policy.json"
STAGES = ("reload", "cached", "off", "default_calls", "lookup", "read", "decode",
          "inspect", "identity", "libraries")


def run(path, index):
    import axon
    import numpy as np
    import _axon_gpu as gpu

    rt = axon.Runtime(gpu_profile=path)
    off = axon.Runtime(profile="off")
    ctx = rt.cuda
    x = np.arange(1024 * 1024, dtype=np.float32).reshape(1024, 1024)
    a, b = ctx.upload(x), ctx.empty(x.shape, x.dtype)
    other = off.cuda
    u, v = other.upload(x), other.empty(x.shape, x.dtype)
    raw = path.read_bytes()
    doc = json.loads(raw)
    key = ("transpose", 32, 1024, 1024, 1024, 1000)
    if key not in gpu.load(path, ctx, True)[0]:
        raise ValueError("requires the current GPU, build, boot and a validated 1024² FP32 tile rule")
    order = random.Random(index)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["fingerprint", "process", "block", "position", "stage", "iterations", "elapsed_ns"])
    plan_for = {
        "reload": lambda: rt.prepare_transpose(a, out=b, expected_calls=1000),
        "cached": lambda: rt.prepare_transpose(a, out=b, expected_calls=1000),
        "off": lambda: off.prepare_transpose(u, out=v, expected_calls=1000),
        "default_calls": lambda: rt.prepare_transpose(a, out=b),
    }
    steps = dict(read=path.read_bytes, decode=lambda: json.loads(raw),
                 inspect=lambda: gpu.inspect(doc, explicit=True),
                 identity=lambda: gpu.identity(ctx), libraries=gpu.libraries)
    for block in range(-2, 30):
        order_in_block = order.sample(STAGES, len(STAGES))
        for position, stage in enumerate(order_in_block):
            repeat = 1
            if stage in plan_for:
                if stage == "reload":
                    rt.clear_cache()
                elif stage != "off":
                    gpu.select(rt, ctx, "transpose", a, 1024, 1000)
                bind = plan_for[stage]
                start = perf_counter_ns()
                plan = bind()
                elapsed = perf_counter_ns() - start
                expected = "transpose_tiled" if stage in ("reload", "cached") else "transpose"
                chosen = off if stage == "off" else rt
                if chosen.last_selection["kernel"] != expected:
                    raise ValueError("unexpected kernel selection")
                np.testing.assert_array_equal(plan.execute().to_host(), x.T)
                del plan
            elif stage == "lookup":
                gpu.select(rt, ctx, "transpose", a, 1024, 1000)
                repeat = 200
                start = perf_counter_ns()
                for _ in range(repeat):
                    result = gpu.select(rt, ctx, "transpose", a, 1024, 1000)
                elapsed = perf_counter_ns() - start
                if result != (gpu.FLAGS["transpose"], -1):
                    raise ValueError("expected a cached match")
            else:
                step = steps[stage]
                start = perf_counter_ns()
                value = step()
                elapsed = perf_counter_ns() - start
                del value
            if block >= 0:
                writer.writerow([doc["fingerprint"], index, block, position, stage, repeat, elapsed])


def summarize(paths):
    samples = {}
    fingerprints = set()
    for path in paths:
        with path.open() as stream:
            for r in csv.DictReader(stream):
                key = (int(r["process"]), int(r["block"]), r["stage"])
                fingerprints.add(r["fingerprint"])
                repeat = int(r["iterations"])
                if key in samples or repeat != (200 if key[-1] == "lookup" else 1) or int(r["elapsed_ns"]) <= 0:
                    raise ValueError("invalid timing row")
                samples[key] = int(r["elapsed_ns"]) / repeat / 1000
    ids = sorted({key[0] for key in samples})
    if len(fingerprints) != 1 or len(samples) != len(ids) * 30 * len(STAGES):
        raise ValueError("incomplete or mismatched samples")
    print("stage," + ",".join(f"process_{i}_us" for i in ids) + ",median_of_medians_us")
    for stage in STAGES:
        medians = [median(samples[i, j, stage] for j in range(30)) for i in ids]
        print(stage, *(f"{v:.4f}" for v in medians + [median(medians)]), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=int)
    mode.add_argument("--summarize", nargs="+", type=Path)
    args = parser.parse_args()
    if args.run is not None:
        run(args.policy, args.run)
    else:
        summarize(args.summarize)
