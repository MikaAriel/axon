#!/usr/bin/env python3
"""Verify AXON follow-up evidence and reproduce the published tables offline."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]/"tools"))
import authorize_gpu_policy as admission
import benchmark_gpu_async as batch
import benchmark_gpu_linear as linear
import rt_followup as rt
import rt_vm
import summarize_cuda_l2 as l2
import summarize_gpu_timeline as timeline
import trace_gpu_plan as trace

DEVICES = ("v100", "gb10", "a4000-0", "blackwell", "a4000-2")


def check(test):
    if not test:
        raise ValueError("incomplete or inconsistent fourth-stage evidence")


def table(data):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return text.getvalue().encode()


def read(p):
    return json.loads(p.read_bytes())


def worker(device, root, seen):
    doc = read(root/"worker.json")
    rt.validate(doc, require_cuda=True, require_joint=True)
    p, hw = doc["protocol"], doc["hardware"]
    check(not p["rt"] and p["counts"] == [1] and p["iterations"] == 10000 and
          p["freshness_us"] == 2000 and p["period_us"] == 1000 and p["slots"] == 2)
    for cpu in p["cpus"] + [p["worker_cpu"]]:
        siblings = {(hw["boot"], i) for i in hw["siblings"][str(cpu)]}
        check(siblings and not seen.intersection(siblings))
        seen.update(siblings)
    sample = doc["blocks"][0]["workers"][0]
    return dict(device=device, **doc["summary"][0], max_service_ns=sample["max_service_ns"],
                max_queue_ns=sample["max_queue_ns"], p99_age_ns=sample["worker_consumption_age_ns"]["p99"])


def guest():
    path = ROOT/"debian-rt"
    affinity = read(path/"affinity.json")
    check(affinity["concurrent"] is False and len(affinity["masks"]) == 4 and
          rt_vm.conflicts([dict(allowed=s) for s in affinity["masks"]]) == affinity["conflicts"])
    rows = []
    for name in ("sweep", "memory", "network", "overload"):
        doc = read(path/(name+".json"))
        rt.validate(doc, require_joint=True)
        p = doc["protocol"]
        check(p["rt"] and p["target"] == "vm" and p["device"] == -1 and doc["host_placement"] is None)
        traffic = 0
        if name in ("memory", "network"):
            load = read(path/(name+"-load.json"))
            check(p["load"] == name == load["load"] and load["exit_code"] == 0 and
                  load["cpu"] not in p["cpus"]+[p["worker_cpu"]] and
                  load["start_ns"] <= doc["blocks"][0]["origin_mono_ns"] and
                  load["end_ns"] >= doc["blocks"][-1]["end_mono_ns"] and
                  load["cycles"]*load["payload_bytes"] == load["total_bytes"] > 0)
            traffic = round(1e9 * load["total_bytes"]/(load["end_ns"]-load["start_ns"]))
        rows.extend(dict(run=name, payload_bytes_per_s=traffic, **s) for s in doc["summary"])
    return rows


def verify():
    gpu, batches, ops, workers, cache = [], [], [], [], []
    seen = set()
    for device in DEVICES:
        path = ROOT/device
        boot = path/"boot"
        result = admission.verify(boot)
        record = result["summary"]
        context = result["manifest"]["context"]
        check(not record["reviewed"])
        calls = [a for t in read(boot/"confirm.json")["runs"][0]["trials"] for a in t["cases"]]
        calls += read(boot/"audit.json")["cases"]
        gpu.append(dict(device=device, selected=record["selected"], passed=record["passed"],
                        measured_calls=sum(2*len(a["pairs"])*a["key"][-1] for a in calls)))
        doc = read(path/"linear.json")
        fields = ("identity", "host", "libraries", "boot")
        check(all(doc[k] == context[k] for k in fields))
        info = linear.verify(doc)
        check(info["checked"] == 3840)
        for case in info["cases"]:
            bits,m,k,n,w = case["key"]
            t = case["median_total_ns"]
            ops.append(dict(device=device, bits=bits, m=m, k=k, n=n, weight=w,
                            fused_blocks=case["fused_blocks"], transpose_bytes=n*k*bits//8,
                            transposes_per_block=1 if w == "fixed" else doc["calls"],
                            bias_intermediate_bytes_if_fused=m*n*bits//8, **t))
        for variant in ("async", "distinct", "alternate" if device == "gb10" else "sibling"):
            if device == "v100" and variant == "sibling":
                continue
            obj = batch.read_record(path/(variant+".json.gz"))
            check(all(obj[k] == context[k] for k in fields))
            data = batch.verify(obj)
            check(obj["blocks"] == 12)
            for c in obj["cases"]:
                caller, helper = obj["caller"], c["workers"]["events"]
                check(len(caller["allowed"]) == len(helper["allowed"]) == 1)
                same_core = all(caller[k] == helper[k] for k in ("core", "socket"))
                check((caller == helper) == (variant == "async") and same_core == (variant in ("async", "sibling")))
                for factor in obj["factors"]:
                    r, = [row for row in data["cases"] if (row["n"],row["batch"],row["factor"]) ==
                          (c["n"],c["batch"],factor)]
                    rows = [s for s in c["rows"] if s["factor"] == factor]
                    batches.append(dict(device=device, placement="single" if variant=="async" else variant,
                                        n=c["n"], batch=c["batch"], cpu_factor=factor,
                                        cpu_steps=rows[0]["steps"],
                                        wins=r["wins_vs_sync"]["events"], **r["median_ns"]))
        workers.append(worker(device, path, seen))
        if device != "v100":
            with gzip.open(path/"l2.csv.gz", "rt") as stream:
                cache.extend(l2.summarize(device, stream, 100, 6, 1024))
    tail = [batch.read_record(ROOT/"v100"/f"trial{i}.json.gz") for i in (1, 2, 3, 4)]
    check(all(d["cases"][0]["steps"] == [49] and d["identity"] == read(ROOT/"v100"/"boot"/"environment.json")["identity"]
              for d in tail))
    review = batch.review(tail)
    traced = ROOT/"gb10"/"trace"
    timelines = [timeline.summarize(read(traced/(v+".json"))) for v in ("staged", "pinned", "events")]
    for name in ("query", "ncu-gemv", "ncu-masked_pool"):
        check(trace.inspect_metrics(traced/(name+".txt"))["status"] == "counter_permission_denied")
    return {"gpu.csv": table(gpu), "linear.csv": table(ops), "batches.csv": table(batches),
            "workers.csv": table(workers), "guest.csv": table(guest()), "cache.csv": table(cache),
            "tail.json": (json.dumps(review, indent=2)+"\n").encode(),
            "timeline.json": (json.dumps(timelines, indent=2)+"\n").encode()}


def manifest():
    return "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
                   for p in sorted(ROOT.rglob("*")) if p.is_file() and p.suffix != ".pyc" and
                   p.name not in ("README.md", "SHA256SUMS")).encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--generate", action="store_true", help="create missing tables for a NEW capture only")
    args = cli.parse_args()
    if not args.generate:
        check(manifest() == (ROOT/"SHA256SUMS").read_bytes())
    for name, data in verify().items():
        if args.generate:
            with (ROOT/name).open("xb") as f:
                f.write(data)
        check((ROOT/name).read_bytes() == data)
    if args.generate:
        with (ROOT/"SHA256SUMS").open("xb") as f:
            f.write(manifest())
    print("Verified 5 single-boot GPU captures, 8 summary files and diagnostic records")


if __name__ == "__main__":
    main()
