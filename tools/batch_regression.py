#!/usr/bin/env python3
"""Collect paired --order runs and diagnose repeatable batch regressions."""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

SIZES = (128, 256, 512, 1024, 2048, 4095, 4096, 4097, 8192)
ORDERS = ("ordered", "swap_first", "reverse", "shuffled", "gapped")
HEADER = "jobs,round,position,order,cpu,ns,verified".split(",")
SCHEMA = "axon.batch-order.v1"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(doc):
    payload = {k: v for k, v in doc.items() if k != "digest"}
    return digest(json.dumps(payload, sort_keys=True, allow_nan=False).encode())


def schedule(pairs, seed):
    require(type(pairs) is int and pairs in range(2, 65, 2), "use 2..64 even pairs")
    require(type(seed) is int and 0 <= seed < 2**32, "invalid seed")
    groups = ["AA", "AA"] + ["AB", "BA"] * (pairs // 2)
    random.Random(seed).shuffle(groups)
    return [(pair, (seed+i) % 2**32) for i, pair in enumerate(groups)]


def parse(raw, cpu, rounds):
    require(type(cpu) is int and cpu >= 0 and type(rounds) is int and 1 <= rounds <= 10000,
            "invalid CPU or round count")
    reader = csv.reader(io.StringIO(raw))
    require(next(reader, None) == HEADER, "invalid --order header")
    times = defaultdict(list)
    positions = []
    seen = set()
    for row in reader:
        n, r, pos, order, core, ns, ok = row
        n, r, pos, core, ns = map(int, (n, r, pos, core, ns))
        require(n in SIZES and r in range(rounds) and order in ORDERS and pos in range(len(ORDERS))
                and core == cpu and 0 < ns < 2**63 and ok == "1", "invalid or unverified sample")
        require((n,r,pos) not in seen and len(times[n,order]) == r, "duplicate or reordered round")
        seen.add((n,r,pos))
        times[n,order].append(ns)
        positions.append((n,r,pos,order))
    require(len(seen) == len(SIZES)*len(ORDERS)*rounds, "incomplete sweep")
    return positions, {key: median(values) for key, values in times.items()}


def check(doc):
    require(doc["schema"] == SCHEMA and doc["digest"] == fingerprint(doc), "invalid batch record")
    require(set(doc["binaries"]) == {"A", "B"} and all(
        re.fullmatch("[0-9a-f]{64}", value) for value in
        [doc["boot"], doc["machine"], *doc["binaries"].values()]), "missing identity")
    expected = schedule(doc["pairs"], doc["seed"])
    require(len(doc["blocks"]) == len(expected), "missing blocks")
    ratios = defaultdict(lambda: defaultdict(list))
    for (pair, seed), block in zip(expected, doc["blocks"]):
        require(block["pair"] == pair and block["seed"] == seed, "schedule changed")
        (p, first), (q, second) = [parse(raw, doc["cpu"], doc["rounds"]) for raw in block["csv"]]
        require(p == q, "unmatched inputs")
        a, b = (second, first) if pair == "BA" else (first, second)
        for key, value in a.items():
            ratios[key][pair].append(b[key] / value)
            if pair != "AA":
                ratios[key]["relative"].append(b[key] / b[key[0], "ordered"])
    return ratios


def median_interval(values):
    """Distribution-free two-sided >=95% interval for independent boot medians."""
    xs = sorted(values)
    n = len(xs)
    tail = 0
    for k in range(n):
        tail += math.comb(n, k)
        if 40 * tail > 2**n:
            return (xs[k-1], xs[n-k]) if k else None


def compare(docs):
    require(1 <= len(docs) <= 256, "expected 1..256 records")
    trials = [check(d) for d in docs]
    require(len({d["boot"] for d in docs}) == len(docs), "repeated boot")
    for d in docs:
        for field in ("machine", "cpu", "binaries", "rounds", "pairs"):
            require(d[field] == docs[0][field], "comparison mismatch: " + field)
    same = docs[0]["binaries"]["A"] == docs[0]["binaries"]["B"]
    for n in SIZES:
        for order in ORDERS:
            rows = [trial[n,order] for trial in trials]
            ratios = [median(r["AB"] + r["BA"]) for r in rows]
            aa = max(abs(x-1) for row in rows for x in row["AA"])
            ab, ba, rel = (median(median(r[k]) for r in rows) for k in ("AB", "BA", "relative"))
            interval = median_interval(ratios)
            result = "inconclusive"
            if interval and not same and aa <= .05 and abs(ab/ba - 1) <= .05:
                lo, hi = interval
                if lo > 1.05:
                    result = "regression"
                elif hi <= .95:
                    result = "improved"
                elif hi <= 1.05:
                    result = "within_tolerance"
            yield dict(jobs=n, order=order, boots=len(rows), b_over_a=median(ratios),
                       ab_b_over_a=ab, ba_b_over_a=ba, max_aa_deviation=aa, b_over_ordered=rel,
                       median_interval_95=interval, diagnostic=result)


def collect(args):
    require(not args.output.exists(), "choose a new output file")
    require(args.cpu >= 0 and 1 <= args.rounds <= 10000, "invalid CPU or round count")
    paths = {"A": args.original.resolve(), "B": args.candidate.resolve()}
    def binaries():
        return {key: digest(path.read_bytes()) for key, path in paths.items()}
    identity = (Path("/etc/machine-id").read_bytes().strip(), platform.machine(), platform.release())
    boot = Path("/proc/sys/kernel/random/boot_id").read_bytes().strip()
    require(boot and identity[0], "boot or machine identity unavailable")
    doc = dict(schema=SCHEMA, cpu=args.cpu, rounds=args.rounds, seed=args.seed, pairs=args.pairs,
               machine=digest(repr(identity).encode()), boot=digest(boot), binaries=binaries(), blocks=[])
    for pair, seed in schedule(args.pairs, args.seed):
        raw = []
        for key in pair:
            output = subprocess.check_output(["taskset", "-c", str(args.cpu), paths[key],
                "--order", str(seed), str(args.rounds)], text=True, timeout=600)
            parse(output, args.cpu, args.rounds)
            raw.append(output)
        doc["blocks"].append(dict(pair=pair, seed=seed, csv=raw))
    require(doc["binaries"] == binaries(), "executable changed during collection")
    doc["digest"] = fingerprint(doc)
    check(doc)
    with args.output.open("x") as out:
        json.dump(doc, out, indent=2)
        out.write("\n")
    return doc


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    for key in ("original", "candidate", "output"):
        run.add_argument(key, type=Path)
    run.add_argument("--cpu", type=int, required=True)
    run.add_argument("--pairs", type=int, default=4)
    run.add_argument("--rounds", type=int, default=5)
    run.add_argument("--seed", type=int, default=924)
    sub.add_parser("check").add_argument("file", type=Path)
    sub.add_parser("compare").add_argument("files", type=Path, nargs="+")
    args = cli.parse_args()
    if args.command == "check":
        check(json.loads(args.file.read_bytes()))
        print("Verified one boot. No performance verdict.")
        return
    docs = [collect(args)] if args.command == "run" else [json.loads(f.read_bytes()) for f in args.files]
    print(json.dumps(list(compare(docs)), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, TypeError, csv.Error, subprocess.SubprocessError) as exc:
        sys.exit(f"batch_regression: {exc}")
