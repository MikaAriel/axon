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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=int, choices=range(1, 7))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps(measure(root, args.session), default=dataclasses.asdict, separators=(",", ":")))
