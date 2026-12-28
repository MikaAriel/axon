#!/usr/bin/env python3
"""Launch isolated, version-paired installed CPU wheels with identical workloads."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter_ns

WORKER = Path(__file__).with_name("benchmark_adaptive_python.py")
SESSIONS = range(1, 9)   # first two for exploration, last six for holdout
COUNTS = (1, 8, 32, 128, 512, 513, 1000)
PRODUCT = ["numpy", "native", "fixed", "expr", "direct", "legacy"]
CHAIN = ["numpy", "native", "fixed", "expr", "tile"]


def schedule(session):
    rng = random.Random(31415+(session-1)//2)
    def balanced(items):
        rows = list(items)
        rng.shuffle(rows)
        return rows if session % 2 else rows[::-1]
    jobs = []
    for version in ("previous", "current"):
        extra = ["index"] if version == "current" else []
        # New Runtime + apples-to-apples fresh process for each arm.
        for n in (COUNTS if extra else (1, 513)):
            for arm in (PRODUCT+extra if extra else ("fixed", "legacy")):
                jobs.append((version, [("sensor", 32, n, [arm], "fresh")]))
        windows = []
        for n in (512, 4096):
            modes = ["fixed", "s1", "s31", "s127", "s511"] + extra
            windows.append(("sensor", 32, n, balanced(modes), "reuse"))
        jobs.append((version, windows))
        group = []
        for case in ("small", "sensor", "square"):
            for bits in (32, 64):
                for n in COUNTS:
                    modes = PRODUCT+extra if extra else ["fixed", "expr", "legacy"]
                    group.append((case, bits, n, balanced(modes), "new_shape"))
        jobs.append((version, balanced(group)))
        for case, bits in (("frame", 32), ("frame", 64), ("large", 32)):
            jobs.append((version, [(case, bits, 1, balanced(CHAIN), "runtime")]))
    return balanced(jobs)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(dest, envs, cpu):
    os.sched_setaffinity(0, {cpu})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    dest.mkdir(parents=True, exist_ok=False)
    info = dict(cpu=cpu, worker=sha(WORKER), launcher=sha(Path(__file__)),
                kernel=platform.release(), arch=platform.machine(),
                model=next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text()
                           .splitlines() if s.startswith("model name")), sha256={})
    for session in SESSIONS:
        records = []
        for version, jobs in schedule(session):
            begin = perf_counter_ns()
            p = subprocess.run([envs[version], "-I", "-B", WORKER, str(session), "--execution"],
                               input=json.dumps(jobs), capture_output=True, text=True, env=env,
                               timeout=180, check=False)
            elapsed = perf_counter_ns()-begin
            if p.returncode or p.stderr:
                raise RuntimeError(f"{version} {jobs[0]}: {p.stderr[:1500]}")
            records.append(dict(json.loads(p.stdout), version=version, process_ns=elapsed))
        path = dest / f"session-{session}.json.gz"
        path.write_bytes(gzip.compress(json.dumps(records, separators=(",", ":")).encode(), mtime=0))
        info["sha256"][path.name] = sha(path)
        print(session, len(records), sum(len(r["rows"]) for r in records), flush=True)
    if sha(WORKER) != info["worker"]:
        raise ValueError("benchmark source changed during measurement")
    (dest / "environment.json").write_text(json.dumps(info, sort_keys=True, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--previous", required=True, type=Path, help="1ffa1ea CPU wheel Python executable")
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    collect(args.destination, dict(previous=args.previous, current=args.current), args.cpu)
