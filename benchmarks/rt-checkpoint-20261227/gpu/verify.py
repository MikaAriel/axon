#!/usr/bin/env python3
"""Replay validation of synchronous CUDA worker A-B-B-A captures without GPU access."""
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]/"tools"))
import rt_followup as rt

DEVICES = {"v100": (11, 12), "gb10": (19, 18), "a4000-0": (3, 1),
           "blackwell": (2, 5), "a4000-2": (4, 0)}


def read(name):
    return json.loads((ROOT/"raw"/(name+".json")).read_bytes())


def summary():
    devices = read("devices")
    rt.require([r["device"] for r in devices] == list(DEVICES), "wrong device order")
    seen, cores, used = set(), set(), set()
    rows = []
    for meta in devices:
        name = meta["device"]
        p, w = DEVICES[name]
        token = meta["uuid_sha256"]
        rt.require(re.fullmatch("[0-9a-f]{64}", token) and token not in seen and
                   len(meta["fingerprints"]) == 4, "invalid device binding")
        seen.add(token)
        previous, identity = 0, None
        variants = {0: [], 300: []}
        for i, offset in enumerate((0, 300, 300, 0), 1):
            d = read(f"{name}-{i}")
            rt.validate(d, require_joint=True, require_cuda=True)
            hw = d["hardware"]
            sig = d["fingerprint"]
            rt.require(sig not in used and sig == meta["fingerprints"][i-1], "run mismatch")
            used.add(sig)
            expected = dict(cpus=[p], counts=[1], worker_cpu=w, target="unknown", rt=False, required=True,
                            load="none", iterations=10000, rounds=1, slots=2, period_us=1000,
                            guard_us=100, freshness_us=2000, collect_us=offset, device=0,
                            sim_delay_us=0, thread_env=rt.THREAD_ENV, lead_ms=5000)
            rt.require(d["protocol"] == expected and hw["allowed"] == sorted([p,w]) and
                       d["host_placement"] is None, "unexpected CPU placement or workload")
            if identity is None:
                identity = hw, d["bench_sha256"]
                for cpu in (p,w):
                    siblings = hw["siblings"][str(cpu)]
                    group = {(hw["boot"], core) for core in siblings}
                    rt.require(cpu in siblings and not cores.intersection(group), "shared core")
                    cores.update(group)
            rt.require(identity == (hw, d["bench_sha256"]), "mixed bench or hardware")
            block, = d["blocks"]
            worker, = block["workers"]
            rt.require(block["origin_mono_ns"] > previous and not worker["stale"], "order or correctness")
            previous = block["end_mono_ns"]
            variants[offset].append(worker)
        for offset, members in variants.items():
            totals = {key:sum(r[key] for r in members) for key in rt.COUNT+rt.CHECKPOINT}
            times = {label+"_"+q+"_ns": median(r[metric][q] for r in members)
                     for label,metric in (("age","worker_consumption_age_ns"),
                                          ("cpu","cpu_completion_ns"), ("wake","release_delay_ns"))
                     for q in ("p50","p99")}
            maxima = {key:max(r[key] for r in members)
                      for key in ("max_queue_ns", "max_service_ns", "max_collect_ns")}
            rows.append(dict(device=name, producer=p, worker=w, collect_us=offset,
                             **totals, **times, **maxima,
                             worst_age_ns=max(r["worker_consumption_age_ns"]["max"] for r in members),
                             producer_cpu_pct=round(100*sum(r["producer_cpu_ns"] for r in members)/
                                                    (totals["scheduled"]*1000000), 3)))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


if __name__ == "__main__":
    paths = sorted((ROOT/"raw").glob("*.json")) + [ROOT/"summary.csv"]
    sums = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n" for p in paths)
    rt.require(len(paths) == 22 and sums == (ROOT/"SHA256SUMS").read_text(), "changed files")
    rt.require(summary() == (ROOT/"summary.csv").read_bytes(), "summary mismatch")
    print("Validated 20 non-RT CUDA diagnostics, 5 devices and 200000 scheduled releases")
