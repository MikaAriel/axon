#!/usr/bin/env python3
"""Six fresh CPU graph processes. Save the paired measurements and replay them offline."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path

SESSIONS = range(6)
CASES = ("chain", "join", "control")
COUNT = 1024
DEADLINE_NS = 1_000_000
SOURCES = ("include/axon/task/graph.hpp", "src/graph.cpp", "tests/graph_lifetime_test.cpp",
           "tools/benchmark_graph_lifetime.py")
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(dest, executable, cpu):
    os.sched_setaffinity(0, {cpu})
    dest.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), "unknown")
    metadata = dict(cpu=cpu, model=model, architecture=platform.machine(), system=platform.release(),
                    executable_sha256=digest(executable), graph_budget=4 << 20,
                    deadline_ns=DEADLINE_NS, sources={s: digest(ROOT / s) for s in SOURCES},
                    sha256={})
    for run in SESSIONS:
        args = [executable, "--csv"] + (["--reverse"] if run % 2 else [])
        raw = subprocess.check_output(args, env=env, timeout=60)
        path = dest / f"session-{run}.csv.gz"
        path.write_bytes(gzip.compress(raw, mtime=0))
        metadata["sha256"][path.name] = digest(path)
    if digest(executable) != metadata["executable_sha256"]:
        raise ValueError("executable changed during run")
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def replay(dest):
    metadata = json.loads((dest / "metadata.json").read_text())
    if metadata["sources"] != {s: digest(ROOT / s) for s in SOURCES}:
        raise ValueError("source identity differs")
    stats = {}
    for run in SESSIONS:
        path = dest / f"session-{run}.csv.gz"
        if digest(path) != metadata["sha256"][path.name]:
            raise ValueError(f"hash mismatch in {path.name}")
        with gzip.open(path, "rt") as source:
            rows = csv.DictReader(source)
            for case in CASES:
                for bits in (32, 64):
                    times = [[], []]
                    setup = [None, None]
                    for i in range(COUNT + 1):
                        for second in range(2):
                            j = (run ^ i ^ second) % 2
                            row = next(rows)
                            if (row.pop("case") != case or
                                    [int(row[k]) for k in ("bits", "compact", "second", "iteration")]
                                    != [bits, j, second, i]):
                                raise ValueError("unpaired or reordered samples")
                            info = {k: int(row[k]) for k in ("prepare_ns", "managed_peak", "workspace", "live_peak")}
                            if i and setup[j] != info:
                                raise ValueError("plan changed")
                            setup[j] = info
                            times[j].append(int(row["execute_ns"]))
                    for j in range(2):
                        values = sorted(times[j][1:])
                        stats[case,bits,j,run] = dict(
                            case=case, bits=bits, compact=j, session=run, **setup[j],
                            first_ns=times[j][0], count=COUNT, p50_ns=statistics.median(values),
                            p99_ns=values[(COUNT * 99 + 99) // 100 - 1], max_ns=values[-1],
                            misses=sum(x > DEADLINE_NS for x in values),
                            summed_ns=setup[j]["prepare_ns"] + sum(times[j]))
            if next(rows, None) is not None:
                raise ValueError("extra samples")

    def pairs(case, bits):
        result = dict(case=case, bits=bits)
        for k in ("managed_peak", "p50_ns", "p99_ns", "summed_ns"):
            base, trial = ([stats[case,bits,j,run][k] for run in SESSIONS] for j in (0, 1))
            result["whole_" + k] = statistics.median(base)
            result["compact_" + k] = statistics.median(trial)
            ratios = [y/x for x,y in zip(base, trial)]
            for label, fn in [("min", min), ("median", statistics.median), ("max", max)]:
                result[f"{k}_ratio_{label}"] = round(fn(ratios), 6)
        return result

    for name, rows in (("sessions.csv", list(stats.values())),
                       ("pairs.csv", [pairs(c, b) for c in CASES for b in (32, 64)])):
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        yield dest / name, output.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        if not args.binary or args.cpu is None:
            parser.error("recording requires --binary and --cpu")
        measure(args.directory, args.binary.resolve(), args.cpu)
    for path, data in replay(args.directory):
        if args.verify:
            if path.read_bytes() != data:
                raise ValueError(f"summary mismatch in {path.name}")
        else:
            path.write_bytes(data)
    print("Verified six paired processes with FP32/FP64 chain, join and control.")


if __name__ == "__main__":
    main()
