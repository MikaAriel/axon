"""Audit paired offered traces and summarize all windows. No PyTorch or CUDA needed."""

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import median

import offer_pair as op


def checked_counts(row, n, horizon, deadline):
    for k in (
        "offered",
        "delivered",
        "on_time",
        "late",
        "busy",
        "expired",
        "misses",
        "producer_late",
        "within_window",
    ):
        op.require(type(row[k]) is int and 0 <= row[k] <= n, "invalid count")
    op.require(
        n == row["offered"] == row["delivered"] + row["busy"] + row["expired"]
        and row["delivered"] == row["on_time"] + row["late"]
        and row["misses"] == n - row["on_time"]
        and row["on_time"] <= row["within_window"] <= row["delivered"],
        "lost or duplicated arrival",
    )
    for k, count in (("offered_hz", n), ("delivered_hz", row["within_window"])):
        op.require(math.isclose(row[k], count * 1e9 / horizon), "wrong throughput")
    for k, count in (("producer_lag_ns", n), ("arrival_to_consume_ns", row["delivered"])):
        q = row[k]
        if not count:
            op.require(q is None, "quantiles without observations")
            continue
        order = ["p50", "p95", "p99"] + (["p999"] if count >= 100_000 else []) + ["max"]
        op.require(
            set(q) == set(order)
            and all(type(t) is int and t >= 0 for t in q.values())
            and [q[key] for key in order] == sorted(q.values()),
            "invalid quantiles",
        )
    if row["delivered"]:
        op.require(
            bool(row["late"]) == (row["arrival_to_consume_ns"]["max"] >= deadline),
            "wrong deadline accounting",
        )


def verify(report):
    op.require(
        report["schema"] == "axon.offer-pair.v1"
        and report["slots"] == 1
        and report["hard_rt"] is False
        and report["workload"] == "mlp"
        and report["shape"] == list(op.SHAPE)
        and report["copy_bytes"] == op.COPY_BYTES
        and report["min_background_hz"] == op.MIN_BACKGROUND_HZ
        and report["bg_period_ns"] == op.BG_PERIOD
        and report["engine"] == "native-bridge",
        "different contract",
    )
    seen = set()
    rows = []
    n, rounds = report["releases"], report["rounds"]
    op.require(
        type(n) is int and 1 <= n <= 100_000 and type(rounds) is int and 1 <= rounds <= 12,
        "unexpected sample size",
    )
    for index, case in enumerate(report["cases"]):
        period, burst, load = case["period_us"], case["burst"], case["load"]
        key = (period, burst, load)
        op.require(key not in seen, "duplicate case")
        seen.add(key)
        op.require(
            period in (1000, 10000) and burst in (1, 2, 4) and load in ("solo", "background"),
            "unknown trace",
        )
        interval = period * 1000
        horizon = n * interval
        bg = op.trace(horizon // op.BG_PERIOD, op.BG_PERIOD, 1) if load == "background" else ()
        op.require(
            case["deadline_us"] == period
            and case["horizon_ns"] == horizon
            and case["foreground_sha256"] == op.trace_id(op.trace(n, interval, burst))
            and case["background_sha256"] == op.trace_id(bg),
            "wrong schedule",
        )
        windows = case["windows"]
        op.require(len(windows) == rounds * 2, "incomplete comparison")
        for i, w in enumerate(windows):
            repeat, position = divmod(i, 2)
            op.require(
                w["round"] == repeat
                and w["backend"] == ("eager", "axon")[(index + repeat + position) % 2],
                "incorrect order",
            )
            fg, bulk = w["foreground"], w["background"]
            checked_counts(fg, n * burst, horizon, interval)
            op.require(fg["delivered"] <= n, "one slot served overlapping arrivals")
            if bg:
                checked_counts(bulk, len(bg), horizon, op.BG_PERIOD)
            else:
                op.require(bulk is None, "unexpected background")
            op.require(
                w["met_targets"]
                is (not fg["misses"] and (not bg or bulk["delivered_hz"] >= op.MIN_BACKGROUND_HZ)),
                "wrong pass flag",
            )
        for backend in ("eager", "axon"):
            part = [w for w in windows if w["backend"] == backend]
            fg = [w["foreground"] for w in part]
            p99 = [r["arrival_to_consume_ns"]["p99"] for r in fg if r["delivered"]]
            rows.append(
                dict(
                    period_us=period,
                    burst=burst,
                    load=load,
                    backend=backend,
                    offered=n * burst * rounds,
                    on_time=sum(r["on_time"] for r in fg),
                    median_p99_ns=median(p99) if len(p99) == rounds else None,
                    min_background_hz=min(w["background"]["delivered_hz"] for w in part)
                    if bg
                    else None,
                    met_all=all(w["met_targets"] for w in part),
                )
            )
    op.require(
        seen == set(itertools.product([1000, 10000], [1, 2, 4], ["solo", "background"])),
        "all twelve cases are required",
    )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    print(json.dumps(verify(json.loads(cli.parse_args().report.read_text())), indent=2))
