#!/usr/bin/env python3
"""Matched ordinary NumPy endpoints for an FP32 fixed-weight (X @ W) @ W."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns as clock, thread_time_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import _axon_gpu as policy

SCHEMA = "axon.host-exchange.v1"
BASE = ("numpy", "manual", "chained", "replay", "expression")
TORCH = ("torch_eager", "torch_graph")
WARM = 21


def digest(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def order(paths, block):
    items = list(paths)
    random.Random(610 + block // 2).shuffle(items)
    return items[::-1] if block % 2 else items


def pytorch(w, out):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tw = torch.from_numpy(w).cuda()
        ti, tm, to = (torch.empty_like(tw) for _ in range(3))
        pi, po = (torch.empty(w.shape, dtype=torch.float32, pin_memory=True) for _ in range(2))
        host_in, host_out = pi.numpy(), po.numpy()

        def multiply():
            torch.mm(ti, tw, out=tm)
            torch.mm(tm, tw, out=to)

        ti.copy_(tw)
        for _ in range(5):
            multiply()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            multiply()

    def submit(x, run):
        host_in[...] = x
        ti.copy_(pi, non_blocking=True)
        run()
        po.copy_(to, non_blocking=True)
        stream.synchronize()
        out[...] = host_out

    # Enter stream once per block outside timing, including warmup.
    return stream, (lambda x: submit(x, multiply), lambda x: submit(x, graph.replay))


def collect(n, calls, blocks, use_torch):
    import axon
    import _axon_runtime
    import numpy as np
    from contextlib import ExitStack
    wi = np.random.default_rng(8213).integers(-2, 3, (n, n), dtype=np.int32)
    w = wi.astype("f")
    tmp, out = np.empty_like(w), np.empty_like(w)
    setup = {}
    start = clock()
    rt = axon.Runtime(device="cuda")
    ctx = rt.cuda
    weight = ctx.upload(w)
    setup["context_and_weight"] = clock() - start
    start = clock()
    dynamic = ctx.empty(w.shape)
    plan = ctx.graph((dynamic, weight, weight), _mode="chained")
    pin, pout = ctx.pinned(w.shape), ctx.pinned(w.shape)
    setup["manual"] = clock() - start

    def manual(x):
        pin[...] = x
        dynamic.copy_from(pin)
        plan.execute().to_host(out=pout)
        out[...] = pout

    def numpy(x):
        np.matmul(x, w, out=tmp)
        np.matmul(tmp, w, out=out)

    paths = dict(numpy=numpy, manual=manual)
    slots = {}
    for name in ("chained", "replay"):
        start = clock()
        slot, = rt.prepare_cuda_slots([tmp, weight, weight], stage_host=True, mode=name)
        setup[name] = clock() - start
        slots[name] = slot
        paths[name] = lambda x, s=slot: s.execute(x, out=out)
    start = clock()
    expression = rt.prepare(lambda x, w: (x @ w) @ w, tmp, w, constants=(1,), expected_calls=calls)
    setup["expression"] = clock() - start
    paths["expression"] = lambda x: expression(x, out=out)
    report = dict(schema=SCHEMA, n=n, calls=calls, warmup=WARM, blocks=[], setup_ns=setup,
                  host=policy.host_conditions(), identity=policy.identity(ctx), libraries=policy.libraries(),
                  boot=policy.boot(), torch=None, harness=digest(__file__),
                  helper=digest(_axon_runtime.__file__), extension=digest(axon.__file__),
                  expression_mode=expression.selection["binding"]["graph_mode"])
    if use_torch:
        import torch
        start = clock()
        with torch.inference_mode():
            stream, functions = pytorch(w, out)
        setup["torch_both"] = clock() - start
        paths.update(zip(TORCH, functions))
        report["torch"] = dict(version=str(torch.__version__), cuda=torch.version.cuda,
                               gpu=torch.cuda.get_device_name(0))
    for block in range(blocks):
        xs = np.random.default_rng(6761 + block).integers(-3, 4, (7, n, n), dtype=np.int32)
        # 12*n*n < 2**24, so even the largest possible partial sum is exact.
        expected = list(((xs @ wi) @ wi).astype("f"))
        inputs = list(xs.astype("f"))
        rows = []
        for name in order(paths, block):
            run = paths[name]
            times, cpu = [], []
            with ExitStack() as stack:
                if name in TORCH:
                    stack.enter_context(torch.inference_mode())
                    stack.enter_context(torch.cuda.stream(stream))
                for i in range(-WARM, calls):
                    x = inputs[i % 7]
                    out.fill(np.nan)
                    before = thread_time_ns()
                    start = clock()
                    run(x)
                    elapsed = clock() - start
                    used = thread_time_ns() - before
                    if not np.array_equal(out, expected[i % 7]):
                        raise ValueError((block, name, i))
                    if i >= 0:
                        times.append(elapsed)
                        cpu.append(used)
            rows.append(dict(name=name, wall=times, cpu=cpu, verified=len(times)))
        report["blocks"].append(rows)
    report["stats"] = {k: {f: v for f, v in json.loads(s.diagnostics()).items()
                            if type(v) is int} for k, s in slots.items()}
    return policy.seal(report)


def verify(doc, *, current=True):
    check = policy.check
    check(doc["schema"] == SCHEMA and policy.seal(doc) == doc)
    check(doc["harness"] == digest(__file__) and doc["warmup"] == WARM)
    check(all(policy.valid_digest(doc[k]) for k in ("helper", "extension", "boot")))
    if current:
        check(doc["helper"] == digest(Path(__file__).resolve().parents[1] / "python/_axon_runtime.py"))
    check(doc["n"] in (128, 256) and policy.positive(doc["calls"]))
    check(doc["expression_mode"] in ("chained", "replay"))
    check(len(doc["blocks"]) >= 2 and len(doc["blocks"]) % 2 == 0)
    check(len(doc["host"]["cpus"]) == 1 and all(t == "1" for t in doc["host"]["threads"].values()))
    paths = BASE + (TORCH if doc["torch"] else ())
    calls = doc["calls"]
    submissions = (calls + WARM) * len(doc["blocks"])
    for name in ("chained", "replay"):
        stats = doc["stats"][name]
        check(stats["captures"] == int(name == "replay") and stats["capture_failures"] == 0)
        check(stats["host_exchanges"] == stats["chained_calls"] + stats["replay_calls"] == submissions)
        check(stats["upload_bytes"] == stats["download_bytes"] == submissions * 4 * doc["n"]**2)
        check(stats["replay_calls"] == (submissions - 1 if name == "replay" else 0))
    results = {k: [] for k in paths}
    for b, block in enumerate(doc["blocks"]):
        check([r["name"] for r in block] == order(paths, b))
        for r in block:
            check(r["verified"] == len(r["cpu"]) == len(r["wall"]) == calls)
            check(all(map(policy.positive, r["wall"] + r["cpu"])))
            results[r["name"]].append(r)
    summary = {}
    for k, rows in results.items():
        samples = sorted(t for r in rows for t in r["wall"])
        totals = [sum(r["wall"]) for r in rows]
        summary[k] = dict(total_ms=median(totals)/1e6, p50_us=median(samples)/1000,
                          p99_us=samples[(len(samples)*99-1)//100]/1000,
                          cpu_us=median(t for r in rows for t in r["cpu"])/1000,
                          verified=len(samples), block_ns=totals)
    return summary


def gate(summary, candidate, reference):
    a, b = summary[candidate]["block_ns"], summary[reference]["block_ns"]
    if median(x/y for x, y in zip(a, b)) >= 1 or 3*sum(x < y for x, y in zip(a, b)) < 2*len(a):
        raise ValueError(f"{candidate} did not beat {reference} in paired blocks")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path)
    mode.add_argument("--output", type=Path)
    p.add_argument("--side", choices=(128, 256), type=int, default=128)
    p.add_argument("--calls", type=int, default=1000)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--torch", action="store_true")
    p.add_argument("--require-win", nargs=2, action="append", default=[], metavar=("CANDIDATE", "BASELINE"))
    args = p.parse_args()
    if args.check:
        with gzip.open(args.check, "rt") as f:
            doc = json.load(f)
    else:
        if args.calls <= 0 or args.blocks < 2 or args.blocks % 2:
            p.error("expected positive calls and a positive even block count")
        doc = collect(args.side, args.calls, args.blocks, args.torch)
    summary = verify(doc)
    if args.output:
        with gzip.open(args.output, "xt", encoding="utf8") as f:
            json.dump(doc, f, separators=(",", ":"), allow_nan=False)
    for name, row in summary.items():
        print(f'{name:16} {row["total_ms"]:10.3f} ms  p99 {row["p99_us"]:9.3f} us')
    for candidate, reference in args.require_win:
        gate(summary, candidate, reference)


if __name__ == "__main__":
    main()
