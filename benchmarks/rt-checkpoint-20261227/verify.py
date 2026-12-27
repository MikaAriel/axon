#!/usr/bin/env python3
"""Reconcile ordered A-B-B-A measurements and reproduce the summary offline."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
import rt_followup as rt

# Name, freshness (us), producer count, competing workload.
CONDITIONS = (("tight", 750, 3, "none"), ("regular", 2000, 3, "none"),
              ("single", 2000, 1, "none"), ("memory", 2000, 2, "memory"),
              ("network", 2000, 2, "network"))


def read(path):
    return json.loads(path.read_bytes())


def traffic(path, block, name):
    data = read(path)
    rt.require(data["exit_code"] == 0 and data["load"] == name and data["cpu"] == 3 and
               data["start_ns"] <= block["origin_mono_ns"] < block["end_mono_ns"] <= data["end_ns"] and
               data["payload_bytes"] == (32 << 20 if name == "memory" else 4096) and
               data["cycles"]*data["payload_bytes"] == data["total_bytes"] > 0,
               f"invalid load: {path.name}")
    return round(data["total_bytes"] * 1e9 / (data["end_ns"] - data["start_ns"]))


def summarize(folder):
    identity = None
    end = 0
    results = []
    for name, freshness, count, load in CONDITIONS:
        arms = {0: [], 300: []}
        cpus = list(range(1, count+1))
        for index, offset in enumerate((0, 300, 300, 0), 1):
            stem = f"{name}-{index}"
            doc = read(folder/(stem+".json"))
            rt.validate(doc, require_joint=True)
            p = doc["protocol"]
            expected = dict(cpus=cpus, counts=[count], worker_cpu=0, target="vm", rt=True,
                            required=True, slots=2, period_us=1000, guard_us=100, freshness_us=freshness,
                            collect_us=offset, sim_delay_us=0, device=-1, rounds=1, iterations=10000,
                            thread_env=rt.THREAD_ENV, lead_ms=500, load=load)
            rt.require(expected == p and doc["host_placement"] is None, f"unexpected protocol: {stem}")
            # A guest-only report must never pass the strict placement requirement.
            try:
                rt.validate(doc, strict=True, require_joint=True)
            except ValueError as exc:
                rt.require(str(exc) == "VM placement unverified", "unexpected strict rejection")
            else:
                raise ValueError("guest-only result passed strict placement")
            hw = doc["hardware"]
            current = doc["bench_sha256"], {k:v for k,v in hw.items() if k != "siblings"}
            if identity is None:
                identity = current
            rt.require(current == identity, "mixed hardware, boot or binary")
            block, = doc["blocks"]
            rt.require(block["origin_mono_ns"] > end, "overlapping, duplicated or reordered receipts")
            end = block["end_mono_ns"]
            rate = traffic(folder/(stem+"-load.json"), block, load) if load != "none" else 0
            arms[offset].append((block["workers"], rate))
        for offset, blocks in arms.items():
            workers = [row for rows, _ in blocks for row in rows]
            totals = {k:sum(r[k] for r in workers) for k in rt.COUNT+rt.CHECKPOINT}
            duration = totals["scheduled"]*p["period_us"]*1000
            times = {f"{label}_{q}": median(r[key][q] for r in workers)
                     for label, key in (("age", "worker_consumption_age_ns"), ("cpu", "cpu_completion_ns"),
                                        ("release", "release_delay_ns")) for q in ("p50", "p99")}
            results.append(dict(condition=name, producers=count, freshness_us=freshness,
                                collect_us=offset, **totals, **times,
                                worst_age_ns=max(r["worker_consumption_age_ns"]["max"] for r in workers),
                                worst_release_ns=max(r["release_delay_ns"]["max"] for r in workers),
                                producer_cpu_pct=round(100*sum(r["producer_cpu_ns"] for r in workers)/duration, 3),
                                payload_bytes_per_s=median(rate for _,rate in blocks)))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, help="verify a new run and print CSV")
    args = parser.parse_args()
    if args.summarize:
        sys.stdout.write(summarize(args.summarize))
    else:
        entries = sorted((ROOT/"raw").glob("*.json")) + [ROOT/"summary.csv"]
        sums = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n" for p in entries)
        rt.require((ROOT/"SHA256SUMS").read_text() == sums, "changed measurement files")
        rt.require((ROOT/"summary.csv").read_bytes() == summarize(ROOT/"raw").encode(), "summary mismatch")
        print("Validated 20 guest-only diagnostic runs, 8 competing loads, 440000 scheduled releases")
