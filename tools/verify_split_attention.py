"""Check DIR/<device>-att-<session>.jsonl.gz offline, then emit CSV to stdout.

    python3 -B tools/verify_split_attention.py DIR > summary.csv
    python3 -B tools/verify_split_attention.py DIR --device gb10

Each device needs three complete sessions of tests/split_attention_bench.cpp
--gpu --samples 48. Latency percentiles and paired elapsed/baseline ratios
are nearest ranks over all 144 matched calls. prepare_ns and first_call_ns
are medians of the three per-session observations. total_48_ns is the median
of (one preparation + sum of 48 measured calls) per session, excluding all
four warmups. The two split schedules share a plan and each is charged once.

This verifies recorded error bounds and logical bytes, not individual output
vectors, physical traffic, process independence or device identity. Device
tags are taken from filenames. The collector checks each element against FP64.
"""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median
import sys
import zlib

DEVICES = ("blackwell", "a4000", "2080ti", "gb10")
SESSIONS = (1, 2, 3)
SIZES = (128, 1024, 8192, 32768)
ARMS = ("cpu_only", "gpu_resident", "gpu_streaming", "split_sequential", "split_concurrent")
SAMPLES = 48
WIDTH = 64
STAGES = ("submit", "cpu", "gpu", "wait", "merge")
INTS = """session seed samples warmup sample order tokens width host_tokens elapsed_ns
          prepare_order prepare_ns first_call_ns submit_ns cpu_ns gpu_ns wait_ns merge_ns
          host_bytes device_bytes pinned_bytes peak_pinned_bytes prepare_h2d_bytes
          h2d_bytes d2h_bytes""".split()
FIELDS = set(INTS) | {"arm", "max_abs_error", "rms_error"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def storage(tokens, arm):
    # One batch, one head, one query. All plans keep a byte mask and active flag.
    host = tokens if arm == "cpu_only" else tokens // 2 if arm.startswith("split_") else 0
    tail = tokens - host
    query, summary = WIDTH * 4, (WIDTH + 2) * 4
    kv, mask = 2 * tail * query, 4 * tail
    stream = arm == "gpu_streaming"
    peak = query + summary + kv + mask if tail else 0
    tiles = (tail + 127) // 128
    scratch = ((host - 1) // 128).bit_length() * (WIDTH + 1) * 4 if host else 0
    return dict(host_tokens=host,
                host_bytes=scratch + tokens + 1 + host * (2 * query + 4) + (summary if host else 0),
                device_bytes=peak + (4 << 20) + (tail + 2) * 4 + tiles * query if tail else 0,
                pinned_bytes=query + summary + (kv if stream else 0) if tail else 0,
                peak_pinned_bytes=peak,
                prepare_h2d_bytes=mask + (0 if stream else kv),
                h2d_bytes=query + (kv if stream else 0) if tail else 0,
                d2h_bytes=summary if tail else 0)


def check(row, session):
    require(type(row) is dict and row.keys() == FIELDS, "unexpected fields")
    for name in INTS:
        require(type(row[name]) is int and 0 <= row[name] < 2**64, "invalid " + name)
    tokens, arm = row["tokens"], row["arm"]
    require(row["session"] == session and row["samples"] == SAMPLES and row["warmup"] == 4,
            "wrong session, sample count or warmup")
    require(tokens in SIZES and row["width"] == WIDTH and arm in ARMS, "invalid shape or arm")
    seed = ((0x91AC1E5 ^ tokens) + session * 0x9E3779B9) % 2**32
    require(row["seed"] == seed, "unexpected input seed")
    for name, value in storage(tokens, arm).items():
        require(row[name] == value, "invalid " + name)
    require(row["prepare_order"] < 4, "invalid preparation order")
    require(min(row["elapsed_ns"], row["prepare_ns"], row["first_call_ns"]) > 0, "missing time")
    require(sum(row[s + "_ns"] for s in STAGES if s != "gpu") <= row["elapsed_ns"],
            "wall stages exceed elapsed time")
    require((row["cpu_ns"] > 0) == (row["host_tokens"] > 0), "inconsistent CPU timing")
    for name in ("gpu_ns", "submit_ns", "wait_ns"):
        require((row[name] > 0) == (arm != "cpu_only"), "inconsistent " + name)

    # V is in [-2, 2]. Hence |FP64 output| <= 2 and the collector's mixed
    # tolerance cannot exceed this envelope. Account for ten printed digits.
    maximum, rms = row["max_abs_error"], row["rms_error"]
    for error in (maximum, rms):
        require(type(error) in (int, float) and 0 <= error <= 5e-5 + 2e-4 * 2,
                "invalid or out-of-bounds reference error")
    require(rms <= maximum <= math.sqrt(WIDTH) * rms * (1 + 1e-9), "inconsistent RMS error")


def read_session(path, session):
    records, plans, first = {}, {}, {}
    number = 0
    expected = len(SIZES) * SAMPLES * len(ARMS)
    try:
        with gzip.open(path, "rb") as f:
            while line := f.readline(8193):
                number += 1
                require(number <= expected and len(line) <= 8192, "excess or oversized record")
                row = json.loads(line.decode("utf-8"), object_pairs_hook=unique)
                check(row, session)
                tokens, arm = row["tokens"], row["arm"]
                # The collector emits a contiguous token block in execution order.
                index = (number - 1) % (SAMPLES * len(ARMS))
                sample, order = divmod(index, len(ARMS))
                require((row["sample"], row["order"]) == (sample, order), "wrong pair/order")
                if not index:
                    require(tokens not in records, "duplicate token block")
                    records[tokens] = {a: [] for a in ARMS}
                    current = tokens
                require(tokens == current, "mixed token blocks")
                calls = records[tokens][arm]
                require(len(calls) == sample, "duplicate or missing arm within a pair")
                calls.append(row)
                plan = "split" if arm.startswith("split_") else arm
                prepared = (row["prepare_order"], row["prepare_ns"])
                require(plans.setdefault((tokens, plan), prepared) == prepared, "plan setup changed")
                initial = row["first_call_ns"]
                require(first.setdefault((tokens, arm), initial) == initial, "first call changed")
        require(number == expected, f"expected {expected} rows, found {number}")
        for tokens in SIZES:
            orders = {order for (size, _), (order, _) in plans.items() if size == tokens}
            require(orders == set(range(4)), "duplicate plan preparation order")
        return records
    except (ValueError, RecursionError, OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"{path.name}:{number}: {exc}") from exc


def rank(values, percentile):
    data = sorted(values)
    return data[(len(data) * percentile - 1) // 100]


def summarize(device, tokens, arm, sessions):
    groups = [session[tokens][arm] for session in sessions]
    rows = [r for group in groups for r in group]
    ns = [r["elapsed_ns"] for r in rows]
    totals = [group[0]["prepare_ns"] + sum(r["elapsed_ns"] for r in group) for group in groups]
    payload = storage(tokens, arm)
    result = dict(device=device, tokens=tokens, arm=arm, n=len(rows),
                  p50_ns=rank(ns, 50), p95_ns=rank(ns, 95), p99_ns=rank(ns, 99), max_ns=max(ns),
                  prepare_ns=median(g[0]["prepare_ns"] for g in groups),
                  first_call_ns=median(g[0]["first_call_ns"] for g in groups),
                  total_48_ns=median(totals), **payload,
                  peak_payload_bytes=sum(payload[k] for k in ("host_bytes", "peak_pinned_bytes", "device_bytes")),
                  max_abs_error=max(r["max_abs_error"] for r in rows),
                  max_rms_error=max(r["rms_error"] for r in rows))
    for stage in STAGES:
        result[stage + "_p50_ns"] = rank((r[stage + "_ns"] for r in rows), 50)
    for baseline in ("cpu_only", "gpu_resident", "gpu_streaming", "split_sequential"):
        reference = [r["elapsed_ns"] for s in sessions for r in s[tokens][baseline]]
        ratios = (a / b for a, b in zip(ns, reference))
        result["ratio_to_" + baseline + "_p50"] = format(rank(ratios, 50), ".8g")
    return result


def verify(directory, devices):
    expected = {f"{d}-att-{s}.jsonl.gz" for d in devices for s in SESSIONS}
    actual = {p.name for p in directory.glob("*-att-*.jsonl.gz")
              if devices == DEVICES or p.name.split("-att-")[0] in devices}
    require(actual == expected, "missing or unexpected captures: " + ", ".join(sorted(actual ^ expected)))
    results, seen = [], {}
    for device in devices:
        sessions = []
        for session in SESSIONS:
            path = directory / f"{device}-att-{session}.jsonl.gz"
            records = read_session(path, session)
            timings = tuple(row["elapsed_ns"] for t in SIZES for a in ARMS for row in records[t][a])
            if timings in seen:
                raise ValueError(f"{path.name} duplicates all timing samples of {seen[timings]}")
            seen[timings] = path.name
            sessions.append(records)
        for tokens in SIZES:
            for arm in ARMS:
                results.append(summarize(device, tokens, arm, sessions))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=DEVICES, help="restrict verification to one device")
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
