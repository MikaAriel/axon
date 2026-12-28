#!/usr/bin/env python3
"""Expand the original latency vectors to CSV on stdout, leaving the archive immutable."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def emit(out):
    out.writerow(("series", "device", "session", "workload", "arm", "route", "direction", "bytes",
                  "index", "phase", "elapsed_ns", "submit_ns", "cpu_thread_ns"))
    for path in sorted((ROOT/"pcie").glob("*.jsonl")):
        rows = iter(map(json.loads, path.read_text().splitlines()))
        header = next(rows)
        for r in rows:
            for step, (submit, elapsed, cpu) in enumerate(r["samples"]):
                out.writerow(("transfer", header["device"], header["session"], "transfer", r["path"],
                              r["path"], r["direction"], r["bytes"], step, "warm" if step else "first",
                              elapsed, submit, cpu))
    for folder in ("workloads", "fresh"):
        for path in sorted((ROOT/folder).glob("*.jsonl")):
            tag = path.stem.split("-")[1]
            for r in map(json.loads, path.read_text().splitlines()):
                for arm in r.get("arms", [r]):
                    label = arm.get("mode", arm["route"])
                    route = arm.get("selected", arm["route"])
                    if route == "observe":
                        route = r["arms"][0]["route"]
                    prefix = (folder, tag, r["session"], r["case"], label, route, "", "")
                    if "first" in arm:
                        out.writerow((*prefix, 0, "first", arm["first"], "", ""))
                    for step, elapsed in enumerate(arm["ns"], 1):
                        out.writerow((*prefix, step, "warm", elapsed, "", ""))
    for folder in ("wheel", "wheel-sampled"):
        for path in sorted((ROOT/folder).glob("*.json")):
            r = json.loads(path.read_text())
            for phase, arms in zip(("train", "validation", "application"),
                                   [trial["raw_ns"] for trial in r["train"]]+[r["ns"]]):
                for arm, values in arms.items():
                    route = (r["actual"] if arm == "apply" else
                             r["baseline"] if arm in ("baseline", "observe") else arm)
                    for step, elapsed in enumerate(values, 1):
                        out.writerow((folder, "cpu", r["session"], "small", arm, route, "", "",
                                      step, phase, elapsed, "", ""))


if __name__ == "__main__":
    emit(csv.writer(sys.stdout, lineterminator="\n"))
