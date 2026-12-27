#!/usr/bin/env python3
"""Collect, check and reproduce CPU constant-matrix panel choices."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import _axon_panels as panels


def read(path):
    if path.stat().st_size > 1 << 20:
        raise ValueError("panel profile exceeds 1 MiB")
    doc = json.loads(path.read_text(encoding="utf-8"))
    panels.check(doc)
    return doc


def write(path, doc):
    panels.check(doc)
    data = json.dumps(doc, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if len(data.encode()) > 1 << 20:
        raise ValueError("panel profile exceeds 1 MiB")
    with path.open("x", encoding="utf-8") as f:
        f.write(data)


def collect(args):
    import numpy as np
    import axon
    if args.cpu is not None:
        if args.cpu not in os.sched_getaffinity(0):
            raise ValueError("CPU outside the allowed set")
        os.sched_setaffinity(0, {args.cpu})
    if not 2 <= args.side or not 20 <= args.calls <= sys.maxsize or args.budget_us < 1:
        raise ValueError("side >= 2, calls >= 20 and a positive time budget required")
    dtype = np.dtype("float64" if args.precision == 64 else "float32")
    size = args.side**2 * dtype.itemsize
    if size * 3 > args.budget_bytes:
        raise ValueError("increase the calibration budget for this matrix size")
    # Collection must always time new trials, even if a reviewed rule is installed.
    rt = axon.Runtime(policy=args.policy, calibrate=True, tune_rounds=args.rounds,
                      calibration_budget_bytes=args.budget_bytes, prepare_budget_us=args.budget_us)
    rt._panel_catalog = None
    matrix = axon.BufferPool(size, 1).empty((args.side, args.side), dtype=dtype)
    matrix.fill(0)
    np.fill_diagonal(matrix, 1)
    b = np.random.default_rng(13).uniform(-1, 1, matrix.shape).astype(dtype)
    plan = rt.prepare_matmul(matrix, rt.constant(b), expected_calls=args.calls)
    reason = rt.last_selection.get("panel_reason")
    if reason != "measured" or rt.panel_profile is None:
        raise ValueError(f"no complete trial for this CPU and workload ({reason})")
    if not np.array_equal(plan.execute(), b):
        raise ValueError("selected plan failed independent output verification")
    return rt.panel_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("collect", help="run a fresh trial using the current AXON extension")
    one.add_argument("--side", type=int, default=128)
    one.add_argument("--calls", type=int, default=10000)
    one.add_argument("--cpu", type=int)
    one.add_argument("--policy", choices=("auto", "throughput", "latency"), default="auto")
    one.add_argument("--precision", choices=(32, 64), type=int, default=64)
    one.add_argument("--rounds", type=int, default=21)
    one.add_argument("--budget-us", type=int, default=1000000)
    one.add_argument("--budget-bytes", type=int, default=4 << 20)
    one.add_argument("--output", type=Path, required=True)
    sub.add_parser("check").add_argument("file", type=Path)
    promote = sub.add_parser("review", help="require agreement across at least three independent boots")
    promote.add_argument("files", type=Path, nargs="+")
    promote.add_argument("--directory", type=Path, required=True)
    verify = sub.add_parser("verify", help="reproduce a reviewed decision from its original records")
    verify.add_argument("--policy", type=Path, required=True)
    verify.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.action == "collect":
            path, doc = args.output, collect(args)
            write(path, doc)
        elif args.action == "check":
            path, doc = args.file, read(args.file)
        else:
            doc = panels.review([read(p) for p in args.files])
            if args.action == "verify":
                path = args.policy
                if read(path) != doc:
                    raise ValueError("reviewed decision differs from supplied evidence")
            else:
                args.directory.mkdir(parents=True, exist_ok=True)
                path = args.directory / (panels.digest(doc["key"]) + ".json")
                write(path, doc)
        print(f'{path}  {doc["scope"]}  {doc["winner"]}  {doc["fingerprint"]}')
    except (OSError, ValueError, OverflowError, RuntimeError, MemoryError, RecursionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
