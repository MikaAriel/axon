"""Validate DIR/<device>-repeat-{1,2,3}.jsonl.gz and emit FP64 repeat CSV.

    python3 -B tools/verify_row_repeats.py DIR [--device gb10]

Latency quantiles use nearest ranks over 3 x 1000 timed calls. Other timing
columns are medians across sessions. setup_wall_ns takes the median of the
three paired sums. The retrospective single-device baseline minimizes this
quantity. Ratios are arm / baseline for the indicated metric. Initialization
is reported separately. RSS and device free bytes are session medians with
the largest RSS and smallest free snapshot also reported. Free bytes are
zero on CPU-only arms because the device snapshot is skipped.

These runs are separate from training and held-out measurements. The collector
checks two preflight outputs and only the final output of each 1000-call
block. This verifier checks the recorded error envelope. The captures
cannot independently establish the seeds, device identity or other outputs.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import sys
import zlib

DEVICES = ("blackwell", "a4000", "2080ti", "gb10")
SESSIONS = (1, 2, 3)
CASES = [(*shape, bound) for shape in ((65536, 16, 1), (4096, 32, 8)) for bound in (0, 1)]
SINGLES = ("cpu", "blas", "dma", "mapped", "gdr", "lt")
SPLITS = ("h8", "h4", "h2", "h34", "serial", "worker", "hm", "hb")
INTS = "session m k n bound order setup init wall process_cpu rss_kib free_device".split()
FIELDS = set(INTS) | {"arm", "max_error", "ns"}
CALLS = 1000


def arms(device, n):
    excluded = {"blas", "hb", "gdr"} if device == "gb10" else {"mapped", "hm"}
    if device == "2080ti":
        excluded.add("gdr")
    if n == 1:
        excluded.add("lt")
    return [a for a in SINGLES + SPLITS if a not in excluded]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate JSON key")
    return row


def check(row, device, session):
    require(type(row) is dict and row.keys() == FIELDS, "unexpected fields")
    for name in INTS:
        require(type(row[name]) is int and 0 <= row[name] < 2**64, "invalid " + name)
    case = row["m"], row["k"], row["n"], row["bound"]
    arm = row["arm"]
    require(row["session"] == session and case in CASES, "wrong session or workload")
    require(arm in arms(device, row["n"]), "unexpected arm")
    require(min(row[k] for k in ("setup", "init", "process_cpu", "rss_kib")) > 0, "missing measurement")
    if arm in ("cpu", "blas"):
        require(row["free_device"] == 0, "unexpected CPU-only device snapshot")
    ns = row["ns"]
    require(type(ns) is list and len(ns) == CALLS and
            all(type(t) is int and 0 < t < 2**64 for t in ns), "invalid call timings")
    require(sum(ns) <= row["wall"], "call timings exceed wall time")
    # FP64, k terms, each operand in [-1,1].
    error = row["max_error"]
    require(type(error) in (int, float) and 0 <= error <= 2e-11 * (1 + row["k"]) * (1 + 1e-14),
            "invalid reference error")
    return case, arm


def read_session(path, device, session):
    number = 0
    groups = {case: {} for case in CASES}
    try:
        with gzip.open(path, "rb") as f:
            while line := f.readline(32769):
                number += 1
                require(len(line) <= 32768, "oversized record")
                row = json.loads(line.decode("utf-8"), object_pairs_hook=unique)
                case, arm = check(row, device, session)
                require(arm not in groups[case], f"duplicate {case} {arm}")
                groups[case][arm] = row
        for case, group in groups.items():
            expected = set(arms(device, case[2]))
            require(group.keys() == expected, f"{case} missing {sorted(expected - group.keys())}")
            require(sorted(r["order"] for r in group.values()) == list(range(len(group))),
                    f"{case} duplicate or missing position")
        # A single prepared plan is used for the two binding modes.
        for case, group in groups.items():
            if case[-1]:
                continue
            for arm, row in group.items():
                paired = groups[(*case[:-1], 1)][arm]
                for key in ("order", "setup", "init"):
                    require(row[key] == paired[key], f"{case} {arm}: binding modes disagree on {key}")
        return groups
    except (ValueError, RecursionError, OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"{path.name}:{number}: {exc}") from exc


def summarize(device, case, arm, rows):
    m, k, n, bound = case
    samples = sorted(t for row in rows for t in row["ns"])
    count = len(samples)
    return dict(device=device, m=m, k=k, n=n, bound=bound, arm=arm, calls=count,
                p50_ns=samples[(50 * count - 1) // 100], p99_ns=samples[(99 * count - 1) // 100],
                max_ns=samples[-1], wall_1000_ns=median(r["wall"] for r in rows),
                setup_ns=median(r["setup"] for r in rows),
                setup_wall_ns=median(r["setup"] + r["wall"] for r in rows),
                init_ns=median(r["init"] for r in rows),
                process_cpu_ns=median(r["process_cpu"] for r in rows),
                rss_kib=median(r["rss_kib"] for r in rows),
                free_device_bytes=median(r["free_device"] for r in rows),
                max_rss_kib=max(r["rss_kib"] for r in rows),
                min_free_device_bytes=min(r["free_device"] for r in rows),
                max_error=max(r["max_error"] for r in rows))


def verify(directory, devices):
    expected = {f"{d}-repeat-{s}.jsonl.gz" for d in devices for s in SESSIONS}
    actual = {p.name for p in directory.glob("*-repeat-*.jsonl.gz")
              if devices == DEVICES or p.name.split("-repeat-")[0] in devices}
    require(actual == expected, "missing or unexpected captures: " + ", ".join(sorted(actual ^ expected)))
    results, seen = [], {}
    for device in devices:
        sessions = []
        for session in SESSIONS:
            path = directory / f"{device}-repeat-{session}.jsonl.gz"
            groups = read_session(path, device, session)
            timing = tuple(tuple(groups[c][a]["ns"]) for c in CASES for a in sorted(groups[c]))
            if timing in seen:
                raise ValueError(f"{path.name} duplicates all timings of {seen[timing]}")
            seen[timing] = path.name
            sessions.append(groups)
        for case in CASES:
            rows = [summarize(device, case, a, [s[case][a] for s in sessions])
                    for a in arms(device, case[2])]
            best = min((r for r in rows if r["arm"] in SINGLES), key=lambda r: r["setup_wall_ns"])
            baseline = best["setup_wall_ns"]
            for row in rows:
                row["best_single_arm"] = best["arm"]
                row["best_single_setup_wall_ns"] = baseline
                for name in ("setup_wall", "wall_1000", "p50", "p99"):
                    key = name + "_ns"
                    row[name + "_ratio_to_single"] = format(row[key] / best[key], ".9g")
                row["setup_wall_reduction_pct"] = round(100 * (baseline - row["setup_wall_ns"]) / baseline, 6)
                row["setup_wall_gt20"] = int(5 * row["setup_wall_ns"] < 4 * baseline)
                results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=DEVICES)
    args = parser.parse_args()
    try:
        rows = verify(args.directory, (args.device,) if args.device else DEVICES)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
