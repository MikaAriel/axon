#!/usr/bin/env python3
"""Isolated CUDA-only experiment: fixed FP32 snapshots through CPU consumption.

An ephemeral policy is removed after testing. No installation or automatic
device search. Redirect stdout to preserve completed rows on later failure.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

import axon_adaptive as policy
import axon_duplex as duplex
from axon_execution import require

BUDGET, PIN = 128 << 20, 64 << 20


def measure(args, root, arm, session):
    import axon
    import numpy as np

    rng = np.random.default_rng(7400 + session)
    n = args.size
    b = rng.integers(-3, 4, (n, n), dtype=np.int8).astype("f")
    frames = [rng.integers(-3, 4, (args.batch, n, n), dtype=np.int8).astype("f") for _ in range(2)]
    refs = [x @ b for x in frames]  # small integers, exact FP32
    x, out = frames[0], np.empty_like(frames[0])
    raw = []
    kw = dict(app="duplex-alternating-exact", calls=args.calls,
              budget_bytes=BUDGET, pinned_budget_bytes=PIN)
    begin = clock()
    rt = axon.Runtime(profile="off", memory_limit=BUDGET, cuda_ordinal=args.device)
    if arm == "probe":
        plan = duplex._prepare(rt, x, b, out, **kw, mode="probe", root=root)
    else:
        plan = duplex.prepare(rt, x, b, out, **kw, mode=arm, root=root)
    ready = clock()
    for i in range(args.calls):
        start = clock()
        y = plan.submit(frames[i % 2], out=out).wait()
        require(y is out and np.array_equal(out, refs[i % 2]), "wrong output")
        raw.append(clock()-start)
    total = clock()-begin
    info, state, key, reason = plan.diagnostics(), plan.state, plan.key, plan.reason
    del plan
    require(state == "fresh" and info["allocations"] == 1
            and info["weight_h2d_bytes"] == b.nbytes and info["weight_version"] == 1
            and info["h2d_bytes"] == x.nbytes and info["d2h_bytes"] == out.nbytes
            and info["host_copy_bytes"] == x.nbytes + out.nbytes
            and info["transfer"] in ("duplex", "pinned"), "unexpected fallback or transfer")
    # The control excludes adaptive metadata work. Compute its matching key
    # only after releasing the host reservations and stopping the clock.
    if arm == "off":
        key = duplex._review(rt, x, b, out, state=state, **kw)
    require(key is not None and (arm != "probe" or reason == "probe"), "ineligible run")
    return dict(arm=arm, session=session, key=key, state=state, reason=reason,
                setup_ns=ready-begin, total_ns=total, raw_ns=raw, last=info,
                frames_per_s=1e9*args.batch*args.calls/total)


def sample(row):
    ns = sorted(row["raw_ns"])
    count = len(ns)
    info = row["last"]
    pinned = max(info["pinned_startup_bytes"], info["pinned_slot_bytes"] + info["async_pinned_bytes"])
    device = info["peak_bytes"] - info["pinned_startup_bytes"]
    c = policy.Candidate(info["transfer"], row["setup_ns"], ns[(count-1)//2],
                         ns[(99*count-1)//100], count, pinned_bytes=pinned, device_bytes=device,
                         correct=True, ordered=True, available=True)
    return policy.TotalRun(c, row["total_ns"], row["raw_ns"][0], row["key"],
                           row["session"], row["state"], warm_p50_ns=sorted(row["raw_ns"][1:])[(count-2)//2])


def experiment(args, root):
    def pair(session, alternative):
        runs = {}
        for arm in (("off", alternative) if session % 2 else (alternative, "off")):
            start = clock()
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                     *sys.argv[1:], "--child", root, arm, str(session)],
                                    check=True, stdout=subprocess.PIPE, text=True, timeout=180)
            wall = clock()-start
            row = json.loads(result.stdout)
            runs[arm] = sample(row)
            print(json.dumps(dict(**row, process_ns=wall, summary=asdict(runs[arm].candidate))),
                  flush=True)
        return runs["off"], runs[alternative]

    train = [pair(1, "probe")]
    holdout = [pair(i, "probe") for i in range(2, 8)]
    key = train[0][0].key
    limits = dict(state="fresh", calls=args.calls, mode="tune", pinned_bytes=PIN, device_bytes=BUDGET)
    verdict = policy.assess_total(train, holdout, key=key, **limits)
    winner = policy.publish_total(root, key, train, holdout, **limits)
    print(json.dumps(dict(proposal=asdict(verdict), ephemeral=winner)), flush=True)
    # Includes the real lookup cost of a hit (or miss). Never publish this
    # synthetic workload as an end-user profile.
    final = [pair(i, "apply") for i in range(8, 14)]
    require(all(b.candidate.route == (winner or "pinned") and a.key == b.key == key
                for a, b in final), "applied route or key changed")
    check = policy.assess_total(train, final, key=key, **limits)
    print(json.dumps(dict(applied=asdict(check), persisted=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--calls", type=int, default=128)
    parser.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (os.environ.get("AXON_TEST_CUDA") == "1" and args.device >= 0 and
            1 <= args.size <= 512 and 2 <= args.batch <= 16 and 100 <= args.calls <= 1024):
        parser.error("isolated AXON_TEST_CUDA=1 only, size 1..512, batch 2..16 and calls 100..1024")
    if args.child:
        root, arm, session = args.child
        print(json.dumps(measure(args, root, arm, int(session))))
    else:
        with tempfile.TemporaryDirectory() as root:
            experiment(args, root)


if __name__ == "__main__":
    main()
