"""Validate DIR/*.jsonl.gz PCIe captures and write a pooled CSV to stdout.

Each arm's first completion and setup + first completion are summarized
separately. All other quantiles use nearest rank over pooled steady samples.
Logical GB/s uses median completion time, counting both legs of a ping.
A win requires strictly lower steady completion p50 AND p99 in the same
session as the paired pinned reference. Verification counts come from the
collector. This offline check does not re-run transfers or verify payloads.
"""
import argparse
from array import array
import csv
from dataclasses import dataclass
import gzip
from itertools import groupby, product
import json
from pathlib import Path
import sys
import zlib

SIZES = {"solo": (4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304),
         "mixed": (64, 4096, 1048576)}
STREAMING = ("avx2", "avx512", "movdir64b")
SESSIONS = (1, 2, 3)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def expected(header):
    device = header["device"]
    require(type(device) is str and device.strip() and device.isprintable(), "invalid device")
    require(header["mode"] in SIZES, "invalid mode")
    require(type(header["session"]) is int and header["session"] in SESSIONS, "invalid session")
    for name in ("driver", "setup_ns", "gdr_setup_ns", "cc", "headers", "cpu"):
        minimum = 0 if name in ("gdr_setup_ns", "cpu") else 1
        require(type(header[name]) is int and header[name] >= minimum, f"invalid {name}")
    require(header["setup_ns"] >= header["gdr_setup_ns"], "GDR setup exceeds total setup")
    require(type(header["gdr"]) is str, "invalid GDR status")
    for name in ("mapped", "batch", "gdr_ready", *STREAMING):
        require(type(header[name]) is bool, f"invalid {name} flag")

    require(header["gdr_ready"] == (header["gdr"] == "ready"), "inconsistent GDR status")
    require(not header["batch"] or (header["mapped"] and header["headers"] >= 12080
            and header["driver"] >= (13000 if header["headers"] >= 13000 else 12080)),
            "batch ABI mismatch")
    base = ["pinned", "staged"] + [p for p in ("mapped", "batch") if header[p]]
    keys = set()
    for direction, size in product(("h2d", "d2h", "ping"), SIZES[header["mode"]]):
        paths = base.copy()
        if header["gdr_ready"] and direction != "d2h" and size <= 65536:
            paths.append("gdr")
            if size % 64 == 0:
                paths.extend(p for p in STREAMING if header[p])
        keys.update((direction, size, path) for path in paths)
    return keys


@dataclass
class Arm:
    first: int
    setup_first: int
    submit: array
    wall: array  # sorted so that each session can be compared to pinned
    cpu: array


def measure(row, header):
    samples = row["samples"]
    count = 1024 if row["bytes"] <= 16384 else 256 if row["bytes"] <= 262144 else 64
    require(type(samples) is list and len(samples) == count + 1, "incorrect sample count")
    require(type(row["verified"]) is int and row["verified"] == len(samples), "wrong verified count")
    for index, sample in enumerate(samples):
        require(type(sample) is list and len(sample) == 3
                and all(type(v) is int and v > 0 for v in sample)
                and sample[1] >= sample[0], f"invalid timing sample {index}")
    setup = header["setup_ns"]
    if row["path"] not in ("gdr", *STREAMING):
        setup -= header["gdr_setup_ns"]
    first = samples[0][1]
    submit, wall, cpu = zip(*samples[1:])
    return Arm(first, setup + first, array("Q", submit), array("Q", sorted(wall)), array("Q", cpu))


def read_session(path):
    arms = {}
    number = 0
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line, object_pairs_hook=unique)
                require(type(row) is dict, "expected a JSON object")
                if number == 1:
                    header = row
                    keys = expected(header)
                    continue
                key = row["direction"], row["bytes"], row["path"]
                require(type(row["bytes"]) is int and key in keys, f"unexpected arm {key}")
                require(key not in arms, f"duplicate arm {key}")
                arms[key] = measure(row, header)
        require(number, "empty capture")
        missing = sorted(keys - arms.keys())
        require(not missing, f"missing arms {missing[:3]}")
    except (ValueError, KeyError, TypeError, OverflowError, OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"{path.name} line {number} - {exc}") from exc
    return header, arms


def rank(values, permille):
    return values[(len(values) * permille - 1) // 1000]


def summarize(group, sessions):
    require(sessions.keys() == set(SESSIONS), f"{group} needs sessions {SESSIONS}")
    for direction, size, path in sorted(sessions[1]):
        arms = [sessions[i][direction, size, path] for i in SESSIONS]
        refs = [sessions[i][direction, size, "pinned"] for i in SESSIONS]
        require(len({len(a.wall) for a in arms + refs}) == 1,
                f"{group} {direction} {size} {path} inconsistent steady counts")
        wins = sum(all(rank(a.wall, p) < rank(ref.wall, p) for p in (500, 990))
                   for a, ref in zip(arms, refs))
        wall = sorted(v for a in arms for v in a.wall)
        p50 = rank(wall, 500)
        logical_bytes = size * (2 if direction == "ping" else 1)
        yield dict(device=group[0], mode=group[1], direction=direction, bytes=size, path=path,
                   n=len(wall), p50_ns=p50, p99_ns=rank(wall, 990), p999_ns=rank(wall, 999),
                   max_ns=wall[-1], submit_p50_ns=rank(sorted(v for a in arms for v in a.submit), 500),
                   cpu_p50_ns=rank(sorted(v for a in arms for v in a.cpu), 500),
                   logical_GBps=f"{logical_bytes/p50:.9g}",
                   first_p50_ns=rank(sorted(a.first for a in arms), 500),
                   setup_first_p50_ns=rank(sorted(a.setup_first for a in arms), 500),
                   wins_vs_pinned=wins)


def records(directory):
    groups, conditions = {}, {}
    for path in sorted(directory.glob("*.jsonl.gz")):
        header, arms = read_session(path)
        group = header["device"], header["mode"]
        session = header.pop("session")
        del header["setup_ns"], header["gdr_setup_ns"]
        require(conditions.setdefault(group, header) == header, f"{path.name} inconsistent conditions")
        sessions = groups.setdefault(group, {})
        require(session not in sessions, f"{path.name} duplicate session {session} for {group}")
        sessions[session] = arms
    require(groups, f"no *.jsonl.gz files in {directory}")
    return [row for group in sorted(groups) for row in summarize(group, groups[group])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        rows = records(args.directory)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for (device, mode), group in groupby(rows, lambda r: (r["device"], r["mode"])):
        arms = list(group)
        candidates = [r for r in arms if r["path"] != "pinned"]
        wins = sum(r["wins_vs_pinned"] == len(SESSIONS) for r in candidates)
        print(f"{device} {mode}: {len(SESSIONS)} sessions, {len(arms)} arms, "
              f"{sum(r['n'] for r in arms)} steady samples, {wins}/{len(candidates)} alternatives "
              "beat pinned p50 and p99 in every session", file=sys.stderr)


if __name__ == "__main__":
    main()
