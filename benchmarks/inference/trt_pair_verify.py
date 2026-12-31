"""Recompute paired latency summaries from one complete TensorRT JSONL file."""

import argparse
import json
import math
import random
import re
from pathlib import Path
from statistics import median

from trt_pair_build import CASES, require
from trt_pair_run import ROUTES, check_report


def positive(row, keys):
    return all(type(row.get(k)) is int and row[k] > 0 for k in keys)


def same_record(a, b):
    # A JSON boolean is not a numeric measurement, including a zero counter.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def summarize(case, rows, stored, *, paired=False):
    require(
        case in CASES
        and rows
        and stored["case"] == case
        and positive(stored, ["pairs"])
        and stored["pairs"] == len(rows),
        "missing trials",
    )
    first = rows[0]
    routes, receipt = first["order"], first["receipt"]
    require(
        routes and set(routes) <= set(ROUTES) and len(set(routes)) == len(routes),
        "unknown or duplicate route",
    )
    if paired:
        require(
            len(rows) == 10
            and set(routes) == {"direct", "axon"}
            and first["warmup"] == 100
            and first["repeats"] == 2000,
            "expected ten direct/AXON pairs at 100 warmups and 2000 repeats",
        )
    require(
        receipt["case"] == case
        and receipt["tf32"] is False
        and type(receipt["aux_streams"]) is int
        and receipt["aux_streams"] == 0
        and re.fullmatch(r"10\.13\.3(?:\.\d+)?", receipt["tensorrt"])
        and receipt["workspace_limit_bytes"] == 128 << 20
        and positive(receipt, ["build_ns", "plan_bytes", "workspace_limit_bytes"]),
        "invalid plan settings",
    )
    require(
        set(receipt["files"]) == {"model.onnx", "x.f32", "y.f32"}
        and all(
            re.fullmatch("[0-9a-f]{64}", h)
            for h in (receipt["plan_sha256"], *receipt["files"].values())
        ),
        "invalid hash",
    )
    for i, row in enumerate(rows):
        require(
            same_record(row["receipt"], receipt)
            and type(row["index"]) is int
            and row["index"] == i
            and row["case"] == case,
            "trial drift",
        )
        require(
            row["order"] == (routes[::-1] if i % 2 else routes) and set(row["results"]) == set(routes),
            "unbalanced order or missing route",
        )
        require(
            type(row["warmup"]) is int
            and 0 <= row["warmup"] == first["warmup"]
            and type(row["repeats"]) is int
            and 1 <= row["repeats"] == first["repeats"],
            "sample drift",
        )
        for route in routes:
            result = row["results"][route]
            require(
                positive(
                    result,
                    [
                        "p50_ns",
                        "p95_ns",
                        "p99_ns",
                        "p999_ns",
                        "max_ns",
                        "first_ns",
                        "prepare_ns",
                        "process_peak_rss_kib",
                        "verified_calls",
                        "samples",
                    ],
                ),
                "invalid measurement",
            )
            require(
                all(type(result[k]) is int for k in ("h2d_bytes", "d2h_bytes"))
                and all(type(result[k]) in (int, float) for k in ("checksum", "max_abs_error")),
                "invalid byte or output counters",
            )
            check_report(result, route, case, row["warmup"], row["repeats"])
            require(
                result["max_abs_error"] >= 0
                and math.isclose(
                    result["checksum"],
                    first["results"][routes[0]]["checksum"],
                    rel_tol=1e-8,
                    abs_tol=1e-6,
                ),
                "inconsistent checksum",
            )
    measures = {
        route: {
            k: median(row["results"][route][k] for row in rows)
            for k in ("p50_ns", "p95_ns", "p99_ns", "first_ns", "prepare_ns")
        }
        for route in routes
    }
    comparisons = {}
    intervals = {}
    for a, b in [
        ("direct", "axon"),
        ("direct-resident", "axon-resident"),
        ("segmented", "axon"),
        ("python", "axon"),
    ]:
        if a not in routes or b not in routes:
            continue
        key = a + "_over_" + b
        ratios = [r["results"][a]["p50_ns"] / r["results"][b]["p50_ns"] for r in rows]
        comparisons[key] = dict(
            median_speedup=median(ratios),
            p50_wins=sum(r > 1 for r in ratios),
            p99_regressions=sum(r["results"][a]["p99_ns"] < r["results"][b]["p99_ns"] for r in rows),
        )
        if len(rows) >= 10:
            rng = random.Random(4982)
            boot = sorted(median(rng.choices(ratios, k=len(rows))) for _ in range(10000))
            intervals[key] = [boot[249], boot[9749]]
    require(
        stored["comparisons"] == comparisons
        and all(
            type(summary["median_speedup"]) in (int, float)
            and type(summary["p50_wins"]) is int
            and type(summary["p99_regressions"]) is int
            for summary in stored["comparisons"].values()
        ),
        "reported comparison differs from pairs",
    )
    return dict(
        case=case,
        pairs=len(rows),
        repeats=first["repeats"],
        warmup=first["warmup"],
        process_medians=measures,
        comparisons=comparisons,
        pair_bootstrap_95=intervals,
    )


def verify(lines, *, paired=False):
    seen, result, rows = set(), [], []
    for line in lines:
        item = json.loads(line)
        require(item["case"] not in seen, "duplicated case")
        if item["type"] == "pair":
            rows.append(item)
        else:
            require(item["type"] == "summary", "invalid report type")
            result.append(summarize(item["case"], rows, item, paired=paired))
            seen.add(item["case"])
            rows = []
    require(result and not rows, "incomplete report")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="+")
    p.add_argument(
        "--paired",
        action="store_true",
        help="require the 10-pair C++ direct vs AXON protocol (100 warmups and 2000 samples)",
    )
    args = p.parse_args()
    for path in args.file:
        print(
            json.dumps(
                dict(file=path.name, results=verify(path.read_text().splitlines(), paired=args.paired))
            )
        )
