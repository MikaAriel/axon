"""Measure explicit CUDA slots and existing bound plans on the same changing inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns as clock

import axon
import numpy as np
import _axon_policy
import _axon_resident


CASES = ("gemm128x2", "gemm256", "gemv1024")
MODES = ("manual", "staged", "chained", "replay", "auto")
COUNTERS = ("h2d_bytes", "d2h_bytes", "host_copy_bytes", "mapped_bytes", "d2d_bytes", "calls")


def require(condition, error):
    if not condition:
        raise RuntimeError(error)


def inputs(case, seed):
    n = dict(zip(CASES, (128, 256, 1024)))[case]
    rng = np.random.default_rng(seed)
    w = rng.integers(-2, 3, (n, n), dtype=np.int32)
    x = rng.integers(-3, 4, (3, n, 1 if case == "gemv1024" else n), dtype=np.int32)
    # All intermediates fit exactly in FP32. Never compute a reference on the tested GPU.
    if case == "gemv1024":
        y = w @ x
    elif case == "gemm128x2":
        y = (x @ w) @ w
    else:
        y = x @ w
    return w.astype("f"), x.astype("f"), y.astype("f")


def layout(case, x, w):
    if case == "gemv1024":
        return (w, x)
    return (x, w, w) if case == "gemm128x2" else (x, w)


def probe(seed, defer):
    """Same bindings, repeated prepare. No execution of the caller's chain during tuning."""
    w, x, y = inputs("gemm128x2", seed)
    start = clock()
    rt = axon.Runtime(defer_cuda_retry=defer)
    ctx = rt.cuda
    ready = clock()
    weights, dynamic = ctx.upload(w), ctx.upload(x[0])
    bindings = layout("gemm128x2", dynamic, weights)
    uploaded = clock()
    records = []
    for _ in range(4):
        plan = rt.prepare_chain(bindings, expected_calls=1000)
        records.append(rt.last_selection)
        del plan
    # Compare retaining the actual plan with repeatedly looking up the same
    # decision. Both start after the four probes and reuse all data buffers.
    dest = ctx.empty(y[0].shape)
    host = np.empty_like(y[0])
    runs = {}
    for name in (("rebind", "reuse") if seed % 2 else ("reuse", "rebind")):
        samples, reasons = [], []
        for i in range(10):
            t = clock()
            if not i or name == "rebind":
                plan = rt.prepare_chain(bindings, out=dest, expected_calls=1000)
            dynamic.copy_from(x[i % 3])
            plan.execute().to_host(out=host)
            if i == 9 or name == "rebind":
                del plan
            samples.append(clock() - t)
            if not i or name == "rebind":
                reasons.append(rt.last_selection["reason"])
            np.testing.assert_array_equal(host, y[i % 3])
        runs[name] = dict(samples_ns=samples, reasons=reasons)
    return dict(context_ns=ready - start, upload_ns=uploaded - ready, defer=defer,
                prepares=records, runs=runs)


def measure(case, data, calls, mode, endpoint, pinned):
    w, x, y = data
    start = clock()
    rt = axon.Runtime()
    ctx = rt.cuda
    created = clock()
    weight = ctx.upload(w)
    if pinned:
        source = [ctx.pinned(z.shape) for z in x]
        for a, b in zip(source, x):
            a[:] = b
        target = ctx.pinned(y[0].shape) if endpoint == "host" else None
    else:
        source = list(x)
        target = np.empty_like(y[0]) if endpoint == "host" else None
    uploaded = clock()
    dynamic = None
    if mode == "manual":
        dynamic = ctx.empty(x[0].shape)
        plan = ctx.graph(layout(case, dynamic, weight), _mode="chained")
    else:
        plan, = rt.prepare_cuda_slots(layout(case, source[0], weight), expected_calls=calls,
                                      mode="chained" if mode == "staging" else mode,
                                      stage_host=mode == "staging")
    prepared = clock()
    selection = rt.last_selection
    before = json.loads(ctx.diagnostics())
    samples = []
    for i in range(calls):
        j = i % 3
        a = source[j]
        t = clock()
        if mode == "manual":
            dynamic.copy_from(a)
            result = plan.execute()
            if target is not None:
                result.to_host(out=target)
        elif target is None:
            with plan.borrow(a) as result:
                pass  # device result ready; do not transfer on the timed path
        else:
            plan.execute(a, out=target)
        samples.append(clock() - t)
        if target is not None:
            require(np.array_equal(target, y[j]), f"{case}/{mode} wrong result {i}")
    after = json.loads(ctx.diagnostics())
    delta = {k: after[k] - before[k] for k in COUNTERS}
    require(delta["h2d_bytes"] == calls * x[0].nbytes and
            delta["d2h_bytes"] == (calls * y[0].nbytes if target is not None else 0)
            and delta["d2d_bytes"] == delta["mapped_bytes"] == 0, f"unexpected transfers {delta}")
    require(before["device_reserved_bytes"] == after["device_reserved_bytes"], "device storage changed")
    if target is None:
        # Check each of the three input variants on this binding outside the timed sequence.
        np.testing.assert_array_equal(result.to_host(), y[(calls - 1) % 3])
    diag = json.loads(plan.diagnostics())
    actual = diag["mode"]
    require(actual == ("chained" if mode == "manual" else selection["graph_mode"]), "wrong mode")
    require(diag["capture_failures"] == 0 and diag["captures"] == int(actual == "replay" and calls >= 2)
            and diag["replay_calls"] == (calls - 1 if actual == "replay" else 0), "capture mismatch")
    require(sum(diag[k + "_calls"] for k in ("staged", "chained", "replay")) == calls, "dispatch count")
    require(all(p["calls"] == calls and p["provider"] == "cublas" and not p["h2d_bytes"]
                and not p["d2h_bytes"] for p in diag["nodes"]), "unexpected intermediate or provider")
    if target is None:
        for j in range(3):
            if mode == "manual":
                dynamic.copy_from(source[j])
                np.testing.assert_array_equal(plan.execute().to_host(), y[j])
            else:
                np.testing.assert_array_equal(plan.execute(source[j]), y[j])
    diag.pop("nodes")
    t = clock()
    if target is None or mode == "manual":
        del result
    del plan, dynamic, target, a, source, weight, ctx, rt
    release = clock() - t
    return dict(case=case, mode=mode, endpoint=endpoint, pinned=pinned, calls=calls,
                init_ns=created-start, upload_ns=uploaded-created, prepare_ns=prepared-uploaded,
                selection=selection, samples_ns=samples, release_ns=release,
                total_ns=prepared-start+sum(samples)+release, transfer=delta, graph=diag,
                device_reserved_bytes=after["device_reserved_bytes"],
                pinned_reserved_bytes=after["pinned_reserved_bytes"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--probe", choices=("normal", "defer"))
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--calls", type=int, nargs="+", choices=(1, 10, 100, 1000), default=(1, 10, 100, 1000))
    p.add_argument("--modes", nargs="+", choices=(*MODES, "staging"), default=MODES)
    p.add_argument("--endpoint", choices=("host", "device"), default="host")
    p.add_argument("--pageable", action="store_true")
    p.add_argument("--cold", action="store_true", help="single mode and condition in a fresh process")
    args = p.parse_args()
    if "staging" in args.modes and (not args.pageable or args.endpoint != "host"):
        p.error("staging is measured with --pageable and host output")
    if args.cold and (args.probe or any(len(a) != 1 for a in (args.modes, args.cases, args.calls))):
        p.error("cold requires one mode, case and count")
    seed = 10177 + args.block
    record = dict(block=args.block, seed=seed, cold=args.cold, gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                  affinity=sorted(os.sched_getaffinity(0)), numpy=np.__version__, python=sys.version,
                  boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  files={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                         for f in (__file__, axon.__file__, _axon_policy.__file__, _axon_resident.__file__)})
    if args.probe:
        record["probe"] = probe(seed, args.probe == "defer")
    else:
        rows = []
        for case in args.cases:
            data = inputs(case, seed)
            if not args.cold:
                measure(case, data, 3, "replay", args.endpoint, not args.pageable)
            modes = list(args.modes)
            random.Random(334 + args.block // 2).shuffle(modes)
            if args.block % 2:
                modes.reverse()
            for count in args.calls:
                for mode in modes:
                    rows.append(measure(case, data, count, mode, args.endpoint, not args.pageable))
        record["results"] = rows
    print(json.dumps(record, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
