#!/usr/bin/env python3
"""Recompute pool timing quantiles and check cross-thread frame accounting."""
import argparse
import csv
from itertools import product
from pathlib import Path

MODES = ("shared", "dedicated", "batched")
METRICS = ("total", "fill", "wait", "release", "drain")
PERCENTILES = (("p50", 50), ("p99", 99), ("max", 100))
KEY = ["mode", "workers", "held_per_worker", "frame_bytes"]
RAW = KEY + ["iteration", *(m + "_ns" for m in METRICS), "pending", "publishes"]
SUMMARY = KEY + [
    "iterations", "setup_ns", "reserved_bytes", "peak_bytes", "misses", "growths", "drains",
    "pending_per_burst", "publishes_per_burst", "handoff_copy_bytes", "hypervisor",
    "topology_known", "distinct_cpus", "cpus",
    *(f"{m}_{name}_ns" for m in METRICS for name, _ in PERCENTILES),
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(source, fields):
    reader = csv.DictReader(source, strict=True)
    require(reader.fieldnames == fields, "wrong CSV header")
    for row in reader:
        require(None not in row, f"extra column on line {reader.line_num}")
        for key, text in row.items():
            if key in ("mode", "cpus"):
                continue
            require(text and text.isascii() and text.isdecimal(), f"invalid {key} on line {reader.line_num}")
            row[key] = int(text)
        yield row


def validate(summary, samples):
    raw = rows(samples, RAW)
    observed = set()
    cpus = {}
    conditions = set()
    total = 0
    for row in rows(summary, SUMMARY):
        key = tuple(row[k] for k in KEY)
        mode, workers, held, size = key
        rounds = row["iterations"]
        require(key not in observed and mode in MODES and workers > 0 and held in (1, 8, 64)
                and size in (1024, 8192) and 1 <= rounds <= 1_000_000, f"invalid case {key}")
        observed.add(key)
        mask = (row["cpus"] or "").split("+")
        require(len(mask) == workers + 1 and all(v.isascii() and v.isdecimal() for v in mask),
                f"invalid CPU assignment {key}")
        mask = tuple(map(int, mask))
        require(cpus.setdefault(workers, mask) == mask and row["distinct_cpus"] == (len(set(mask)) == len(mask))
                and (row["distinct_cpus"] or workers == 1), f"inconsistent affinity {key}")
        conditions.add((rounds, row["hypervisor"], row["topology_known"]))
        require(len(conditions) == 1 and row["hypervisor"] <= 1 and row["topology_known"] <= 1,
                "conditions changed during sweep")
        pending = 0 if mode == "shared" else workers * held
        publishes = workers * ((held + 31) // 32) if mode == "batched" else pending
        require(row["reserved_bytes"] == row["peak_bytes"] == workers * held * size
                and row["misses"] == row["growths"] == row["handoff_copy_bytes"] == 0
                and row["drains"] == (workers * rounds if pending else 0)
                and row["pending_per_burst"] == pending and row["publishes_per_burst"] == publishes,
                f"invalid pool accounting {key}")
        timings = {m: [] for m in METRICS}
        for index in range(rounds):
            s = next(raw, None)
            require(s and tuple(s[k] for k in KEY) == key and s["iteration"] == index,
                    f"missing or reordered sample {key} at {index}")
            require(s["total_ns"] == s["fill_ns"] + s["wait_ns"] + s["drain_ns"] > 0
                    and s["release_ns"] <= s["wait_ns"] and s["pending"] == pending
                    and s["publishes"] == publishes, f"invalid sample {key} at {index}")
            for m in METRICS:
                timings[m].append(s[m + "_ns"])
        for m, times in timings.items():
            times.sort()
            for name, pct in PERCENTILES:
                require(row[f"{m}_{name}_ns"] == times[(rounds * pct - 1) // 100],
                        f"incorrect {m} {name} for {key}")
        total += rounds
    require(observed and observed == set(product(MODES, cpus, (1, 8, 64), (1024, 8192))),
            "incomplete pool comparison")
    require(next(raw, None) is None, "unexpected trailing sample")
    return len(observed), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()
    try:
        with args.summary.open(newline="") as summary, args.samples.open(newline="") as samples:
            cases, count = validate(summary, samples)
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))
    print(f"validated {count} bursts across {cases} cases")


if __name__ == "__main__":
    main()
