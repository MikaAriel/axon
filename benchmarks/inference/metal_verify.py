"""Verify fresh-process JSONL records before reporting paired medians."""

import argparse
import json
import math
import random
import re
from pathlib import Path
from statistics import median

COUNTS = (1, 16, 128, 1024, 4096)


def check(ok):
    if not ok:
        raise ValueError("inconsistent bare-metal trial")


def positive(x):
    return type(x) is int and x > 0


def check_timing(r):
    check(
        type(r["max_abs"]) in (int, float)
        and type(r["checksum"]) in (int, float)
        and math.isfinite(r["max_abs"])
        and r["max_abs"] >= 0
        and math.isfinite(r["checksum"])
    )
    check(
        r["vram_sampled_bytes"] is None or (r["device"] == "cuda" and positive(r["vram_sampled_bytes"]))
    )
    check(all(positive(r[k]) for k in ("prepare_ns", "first_ns", "warm_total_ns", "rss_kib")))
    times = r["elapsed_ns"]
    check(
        len(times) == len(COUNTS)
        and all(positive(n) for n in times)
        and all(a < b for a, b in zip(times, times[1:]))
        and times[0] >= r["prepare_ns"] + r["first_ns"]
    )
    q = [r["warm_ns"][k] for k in ("p50", "p95", "p99", "max")]
    check(
        all(positive(n) for n in q)
        and q == sorted(q)
        and q[-1] <= r["warm_total_ns"] <= q[-1] * r["samples"]
    )
    if r["fixture"].startswith("mnist-"):
        check(type(r["top1_mismatch"]) is int and r["top1_mismatch"] == 0)


def summarize(rows, rounds=10):
    if not rows:
        raise ValueError("empty measurement")
    check(positive(rounds))
    first = rows[0]
    modes = [r["mode"] for r in rows if r["round"] == 0]
    check(len(modes) == len(set(modes)) and len(modes) >= 2 and len(rows) == len(modes) * rounds)
    check(
        first["device"] in ("cpu", "cuda")
        and type(first["threads"]) is int
        and first["threads"] in (1, 4)
    )
    for key in ("input_sha256", "model_sha256"):
        check(re.fullmatch("[0-9a-f]{64}", first[key]))
    check(positive(first["samples"]) and first["samples"] >= 100)
    by_mode = {key: [] for key in modes}
    for index, r in enumerate(rows):
        i, j = divmod(index, len(modes))
        check(
            all(
                r[k] == first[k] and type(r[k]) is type(first[k])
                for k in ("device", "fixture", "samples", "input_sha256", "model_sha256", "threads")
            )
        )
        check(
            type(r["round"]) is int
            and r["round"] == i
            and type(r["position"]) is int
            and r["position"] == j
        )
        check(r["mode"] == (modes if not i % 2 else modes[::-1])[j] and r["route"] == r["mode"])
        check(
            r.get("gpu_model") == first.get("gpu_model")
            and r.get("audit_order") == first.get("audit_order")
        )
        if "gpu_model" in r:
            check(r["device"] == "cuda" and isinstance(r["gpu_model"], str) and bool(r["gpu_model"]))
        if "audit_order" in r:
            check(type(r["audit_order"]) is bool and (r["device"] == "cpu" or "gpu_model" in r))
        check_timing(r)
        prev = by_mode[r["mode"]]
        if prev:
            check(math.isclose(r["checksum"], prev[0]["checksum"], abs_tol=1e-5, rel_tol=1e-8))
        prev.append(r)

    def mid(k, fn):
        return median(fn(v) for v in by_mode[k])

    values = {}
    for k in modes:
        values[k] = dict(
            warm_us={q: mid(k, lambda v, q=q: v["warm_ns"][q]) / 1e3 for q in ("p50", "p95", "p99")},
            elapsed_ms={
                n: mid(k, lambda v, a=a: v["elapsed_ns"][a]) / 1e6 for a, n in enumerate(COUNTS)
            },
            observed_max_us=max(v["warm_ns"]["max"] for v in by_mode[k]) / 1e3,
            rss_mib=max(v["rss_kib"] for v in by_mode[k]) / 1024,
            throughput=mid(k, lambda v: 3072e9 / (v["elapsed_ns"][4] - v["elapsed_ns"][3])),
        )
    gains = {}
    target = modes[-1]
    for base in modes[:-1]:
        pairs = list(zip(by_mode[base], by_mode[target], strict=True))
        ratios = [a["elapsed_ns"][3] / b["elapsed_ns"][3] for a, b in pairs]
        p50 = [a["warm_ns"]["p50"] / b["warm_ns"]["p50"] for a, b in pairs]
        worse = sum(a["warm_ns"]["p99"] < b["warm_ns"]["p99"] for a, b in pairs)
        ci = None
        if rounds >= 10:
            rng = random.Random(8711)
            dist = sorted(median(rng.choices(ratios, k=rounds)) for _ in range(10000))
            ci = [dist[249], dist[9749]]
        gains[base] = dict(
            total_1024_speedup=median(ratios),
            ci95=ci,
            p50_speedup=median(p50),
            total_wins=sum(r > 1 for r in ratios),
            p99_regressions=worse,
        )
    return dict(
        fixture=first["fixture"],
        device=first["device"],
        thread_budget=first["threads"],
        rounds=rounds,
        target=target,
        medians=values,
        comparisons=gains,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--rounds", type=int, default=10)
    args = p.parse_args()
    for path in args.files:
        print(
            json.dumps(
                summarize([json.loads(s) for s in path.read_text().splitlines()], args.rounds),
                allow_nan=False,
            )
        )
