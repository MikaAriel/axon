#!/usr/bin/env python3
"""Installed CPU wheel integration. Prebound FP32 plan, exact W @ X, no implicit tuning."""
import argparse
import dataclasses
import json
import random
import sys
import tempfile
import time

import numpy as np
import axon
import axon_adaptive as policy
from _axon_transfer import extension_id


def aligned(shape):
    buf = np.empty(int(np.prod(shape))*4+63, np.uint8)
    offset = -buf.ctypes.data % 64
    return np.ndarray(shape, dtype=np.float32, offset=offset, buffer=buf)


def measure(root, session):
    clock = time.perf_counter_ns
    w, x, out = aligned((512, 16)), aligned((16, 1)), aligned((512, 1))
    w.flat[:] = np.arange(w.size) % 7 - 3
    w.flags.writeable = False
    values = np.arange(4*x.size, dtype=np.float32).reshape(4, *x.shape) % 5 - 2
    targets = [w @ frame for frame in values]
    rt = axon.Runtime(profile="off", device="cpu")
    job = dict(app="adaptive-wheel", calls=512, root=root)
    training = []
    for j in range(2):
        np.copyto(x, values[j])
        training.append(policy.profile_matmul(rt, w, x, out, **job, mode="tune",
                                              reference=targets[j], samples=128))
    a, b = training
    if a["key"] != b["key"]:
        raise ValueError("identity drift")
    selected = policy.publish(root, a["key"], a["baseline"], [a["alternative"]],
                              train_id=a["run_id"], holdout_id=b["run_id"],
                              holdout=(b["baseline"], b["alternative"]), calls=512,
                              pinned_bytes=0, device_bytes=0, mode="tune")
    begin = clock()
    base = rt.prepare_matmul(w, x, out, expected_calls=512)
    setup = {"baseline": clock()-begin}
    begin = clock()
    watch = policy.observe_plan(base, capacity=64, sample_every=31)
    setup["observe"] = clock()-begin
    begin = clock()
    actual = policy.prepare_matmul(rt, w, x, out, **job, mode="apply")
    setup["apply"] = clock()-begin
    if actual.method != (selected or base.method):
        raise ValueError("unexpected application")
    funcs = dict(baseline=base.execute, observe=watch.execute, apply=actual.execute)
    rng = random.Random(session)
    timing = {arm:[] for arm in funcs}
    order = []
    for step in range(512):
        arms = list(funcs)
        rng.shuffle(arms)
        order.append("".join(arm[0] for arm in arms))
        frame = (step+2) % 4
        for arm in arms:
            call = funcs[arm]
            begin = clock()
            np.copyto(x, values[frame])
            y = call()
            result = float(y[0, 0]+y[-1, 0])
            elapsed = clock()-begin
            if y is not out or not np.array_equal(out, targets[frame]) or not np.isfinite(result):
                raise ValueError("output mismatch")
            timing[arm].append(elapsed)
    begin = clock()
    seen, dropped, lines = watch.finish()
    drain = clock()-begin
    events = list(map(json.loads, lines.splitlines()))
    if seen != 512 or dropped or len(events) != 17:
        raise ValueError("incomplete sample")
    return dict(session=session, python=list(sys.version_info[:3]), numpy=np.__version__,
                extension=extension_id(), setup=setup, selected=selected, actual=actual.method,
                baseline=base.method, train=training, ns=timing, order=order, correct=True,
                seen=seen, dropped=dropped, events=events, finish_ns=drain)


# Same installed-wheel entry point for both revisions. The parent schedules
# whole processes, never treating calls in one process as independent runs.
def execution(root, session, jobs):
    import os
    from importlib.metadata import distribution
    import resource
    from time import perf_counter_ns as clock
    cases = {"small": (256, 3, 1), "sensor": (512, 16, 1), "square": (128, 128, 128),
             "frame": (94240, 7, 32, 7), "large": (1148550, 7, 32, 7)}
    if len(os.sched_getaffinity(0)) != 1 or any(os.getenv(k+"_NUM_THREADS") != "1"
            for k in ("OMP", "MKL", "OPENBLAS")):
        raise ValueError("one logical CPU and one thread required")

    def measure_product(case, bits, n, arms, state):
        dims = cases[case]
        dtype = np.dtype("f" if bits == 32 else "d")
        chain = len(dims) == 4
        rng = np.random.default_rng(20261228+session)
        def array(shape):
            buf = np.empty(int(np.prod(shape))*dtype.itemsize+63, np.uint8)
            return np.ndarray(shape, dtype=dtype, offset=-buf.ctypes.data % 64, buffer=buf)
        def fixed(shape):
            a = array(shape)
            a[:] = rng.integers(-3, 4, size=shape, dtype=np.int8)
            a.flags.writeable = False
            return a
        out = array((dims[0], dims[-1]))
        out.fill(0)
        if chain:
            a = array(dims[:2])
            b, c = fixed(dims[1:3]), fixed(dims[2:4])
            template = (np.arange(dims[0], dtype=np.int32) % 7).astype(dtype)[:, None]
            frames = rng.integers(-3, 4, (4, 1, dims[1]), dtype=np.int8).astype(dtype)
            # Only seven distinct rows. Check every element of the last frame.
            reference = [(template[:7].astype("i")+x.astype("i")) @ b.astype("i") @ c.astype("i")
                         for x in frames]
            last = (dims[0]-1) % 7
            def produce(i):
                np.add(template, frames[i], out=a)
        else:
            a, b = fixed(dims[:2]), array(dims[1:])
            frames = rng.integers(-3, 4, (4, *b.shape), dtype=np.int8).astype(dtype)
            reference = [a.astype("i") @ x.astype("i") for x in frames]
            last = -1
            def produce(i):
                np.copyto(b, frames[i])
        args = (a, b, c) if chain else (a, b)
        answers = [float(y[0, 0]+y[last, -1]) for y in reference]
        results = []
        for arm in arms:
            produce(0)
            out.fill(0)
            runtime = arm not in ("numpy", "native")
            profile = policy.Profiles(root, "adaptive-wheel") if arm == "index" else "off"
            rt = plan = watch = call = mid = None
            seen = dropped = close_ns = sampled = 0
            method = reason = arm
            ticks, values = [0]*n, [None]*n
            before = clock()
            if runtime:
                rt = axon.Runtime(profile, device="cpu")
            initialized = clock()
            if runtime and state in ("new_shape", "reuse"):
                unit = np.eye(2, dtype=dtype)
                rt.prepare_matmul(unit, unit, np.empty_like(unit), expected_calls=2).execute()
            start = before if state in ("fresh", "runtime") else clock()
            binding = clock()
            if not runtime:
                op = np.matmul if arm == "numpy" else axon.matmul
                if chain:
                    mid = np.empty((dims[0], dims[2]), dtype)
                    def call():
                        op(a, b, out=mid)
                        return op(mid, c, out=out)
                else:
                    def call():
                        return op(a, b, out=out)
            elif arm in ("expr", "tile"):
                expr = (lambda x, w, v: x @ w @ v) if chain else (lambda x, w: x @ w)
                plan = rt.prepare(expr, *args, expected_calls=n, tile_rows=4096 if arm == "tile" else None)
                if chain:
                    def call():
                        return plan(a, b, c, out=out)
                else:
                    def call():
                        return plan(a, b, out=out)
            else:
                if arm == "legacy":
                    plan = policy.prepare_matmul(rt, a, b, out, app="adaptive-wheel",
                                                 root=root, mode="apply", calls=n)
                elif chain:
                    plan = rt.prepare_chain(args, out, expected_calls=n)
                else:
                    plan = rt.prepare_matmul(a, b, out, expected_calls=n,
                                             method="direct" if arm == "direct" else "auto")
                call = plan.execute
            prepared = clock()
            if state == "reuse":
                call()
                if arm.startswith("s") and arm[1:].isdigit():
                    watch = policy.observe_plan(plan, sample_every=int(arm[1:]), capacity=4096)
                    call = watch.execute
                start = clock()
            run = clock()
            for i in range(n):
                t = clock()
                produce(i % 4)
                y = call()
                values[i] = float(y[0, 0]+y[-1, -1])
                ticks[i] = clock()-t
            end = clock()
            if watch is not None:
                t = clock()
                seen, dropped, raw = watch.finish()
                close_ns = clock()-t
                events = [json.loads(line) for line in raw.splitlines()]
                sampled = len(events)
                if (seen != n or dropped or any(e["failed"] for e in events) or
                        [e["sequence"] for e in events] != list(range(1, n+1, int(arm[1:])))):
                    raise RuntimeError("incomplete observation")
            expected = reference[(n-1) % 4]
            if chain:
                expected = expected[np.arange(dims[0]) % 7]
            if (y is not out or any(v != answers[i%4] for i, v in enumerate(values))
                    or not np.array_equal(y, expected)):
                raise RuntimeError("result or ownership mismatch")
            if runtime and not chain and arm not in ("expr", "tile"):
                method, reason = plan.method, rt.last_selection["reason"]
                if arm in ("index", "legacy") and method != ("prepared" if n > 1 else "direct"):
                    raise RuntimeError("empty profile changed the default method")
            results.append(dict(case=case, bits=bits, n=n, state=state, arm=arm, method=method,
                                reason=reason, runtime_ns=initialized-before, bind_ns=prepared-binding,
                                setup_ns=run-start, total_ns=end-start, ns=ticks, correct=True,
                                sampled=sampled, seen=seen, dropped=dropped, close_ns=close_ns,
                                produced_bytes=n*(a if chain else b).nbytes,
                                rss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        return results

    rows = [row for job in jobs for row in measure_product(*job)]
    info = json.loads(distribution("axon-runtime").read_text("direct_url.json"))
    return dict(session=session, python=list(sys.version_info[:3]), numpy=np.__version__,
                extension=extension_id(), wheel=info["archive_info"]["hashes"]["sha256"], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=int, choices=range(1, 9))
    parser.add_argument("--execution", action="store_true", help="read a group of installed-wheel jobs on stdin")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        result = execution(root, args.session, json.load(sys.stdin)) if args.execution else measure(root, args.session)
        print(json.dumps(result, default=dataclasses.asdict, separators=(",", ":")))
