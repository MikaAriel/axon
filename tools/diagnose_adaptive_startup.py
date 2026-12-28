#!/usr/bin/env python3
"""CPU setup diagnostics. Instrumented, synthetic decisions. Never use these rows to tune."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

import numpy as np
import axon
import axon_adaptive as policy
import _axon_transfer as transfer
from _axon_policy import Runtime

ARMS = ("off", "legacy", "empty", "unrelated", "matched")


def arrays():
    def aligned(m, n):
        buf = np.empty(m*n*4+63, np.uint8)
        return np.ndarray((m, n), np.float32, buffer=buf, offset=-buf.ctypes.data % 64)
    w, x, y = aligned(512, 16), aligned(16, 1), aligned(512, 1)
    w.fill(2)
    w.flags.writeable = False
    x.fill(-1)
    return w, x, y


def fixture(directory):
    # Populate a private, ephemeral directory in the *parent* only. The child
    # pays normal cold hardware and module costs. No actual timing is published.
    key = policy.matmul_key(axon.Runtime(profile="off"), *arrays(), app="fixture", calls=512)
    for state in ("fresh", "new_shape"):
        def run(i, name, ns):
            c = policy.Candidate(name, 10000, ns, ns, 512, correct=True, ordered=True, available=True)
            return policy.TotalRun(c, ns*512+10000, ns, key, i, state, warm_p50_ns=ns)
        pairs = [(run(i, "cpu", 2000), run(i, "direct", 1000)) for i in range(1, 8)]
        if policy.publish_total(directory, key, pairs[:1], pairs[1:], state=state, calls=512,
                                pinned_bytes=0, device_bytes=0, mode="tune") != "direct":
            raise RuntimeError("fixture rejected")


def child(arm, root):
    times = {}
    # Inclusive spans. They nest inside prepare or Runtime construction.
    def observe(owner, attr, field):
        original = getattr(owner, attr)
        def wrapped(*args, **kw):
            start = clock()
            try:
                return original(*args, **kw)
            finally:
                times[field] += clock()-start
        setattr(owner, attr, wrapped)
        times[field] = 0
    for item in ((policy, "_read", "read"), (policy, "_open_root", "open_root"),
                 (policy, "resolve", "resolve"), (policy, "matmul_key", "key"),
                 (Runtime, "_hardware", "hardware"), (transfer, "source_id", "source"),
                 (transfer, "extension_id", "extension"), (axon, "prepare_matmul", "native")):
        observe(*item)
    w, x, y = arrays()
    app = "different" if arm == "unrelated" else "fixture"
    option = policy.Profiles(root, app) if arm not in ("off", "legacy") else "off"
    rows = []
    for phase in ("first", "rebind", "again"):
        times = dict.fromkeys(times, 0)
        start = clock()
        if phase == "first":
            rt = axon.Runtime(option)
        bind = clock()
        if arm == "legacy":
            plan = policy.prepare_matmul(rt, w, x, y, app=app, calls=512, root=root, mode="apply")
        else:
            plan = rt.prepare_matmul(w, x, y, expected_calls=512)
        ready = clock()
        result = plan.execute()
        value = float(result[0, 0])
        end = clock()
        if (result is not y or value != -32 or not np.all(y == -32)
                or plan.method != ("direct" if arm == "matched" else "prepared")):
            raise RuntimeError("invalid result or method")
        method = plan.method
        before = clock()
        del plan
        rows.append(dict(arm=arm, phase=phase, method=method, runtime=bind-start if phase=="first" else 0,
                         prepare=ready-bind, first=end-ready, release=clock()-before, **times))
        if phase == "first":
            unit = np.eye(2, dtype="f")
            rt.prepare_matmul(unit, unit, np.empty_like(unit), expected_calls=2).execute()
    print(json.dumps(rows))


def main():
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("run on one logical CPU")
    if len(sys.argv) == 3 and sys.argv[1] in ARMS:
        return child(*sys.argv[1:])
    if len(sys.argv) != 1:
        raise ValueError("no arguments required")
    with tempfile.TemporaryDirectory() as empty, tempfile.TemporaryDirectory() as fake:
        fixture(fake)
        rows = []
        for session in range(1, 7):
            for arm in (ARMS if session%2 else reversed(ARMS)):
                raw = subprocess.check_output([sys.executable, "-I", "-B", Path(__file__), arm,
                        fake if arm in ("matched", "unrelated") else empty], timeout=30)
                rows.extend(dict(session=session, **r) for r in json.loads(raw))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
