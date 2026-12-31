"""Verify complete paired training-input JSON and emit per-route CSV. CPU only."""

import argparse
import csv
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from statistics import median

if __package__:
    from . import train_input as bench
else:
    import train_input as bench


BATCHES = (32, 128)
SEEDS = range(7731, 7736)
SAMPLES, EPOCHS = 4099, 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, *, minimum=0):
    require(
        type(value) in (int, float) and math.isfinite(value) and value >= minimum,
        "invalid numeric measurement",
    )
    return value


def same(value, expected):
    require(math.isclose(number(value), expected, rel_tol=1e-12), "derived measurement mismatch")


@lru_cache(maxsize=len(SEEDS))
def fixture_digest(seed):
    return bench.digest(*bench.fixture(SAMPLES, seed))


def check_run(row, batch):
    for field in ("audit_sha256", "weights_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", row[field]), "invalid digest")
    kernel = row["kernel"]
    if row["route"] == "axon":
        require(
            type(kernel) is dict
            and set(kernel) == {str(batch), str(SAMPLES % batch)}
            and all(type(v) is str and v.strip() for v in kernel.values()),
            "missing full or partial AXON plan",
        )
    else:
        require(kernel is None, "unexpected AXON plan")
    require(type(row["peak_allocated"]) is int and row["peak_allocated"] > 0, "invalid allocation peak")
    number(row["pipeline_prepare_ms"], minimum=1e-6)
    history = row["history"]
    require(type(history) is list and len(history) == EPOCHS, "incomplete epoch history")
    steps = math.ceil(SAMPLES / batch)
    target_ms = None
    elapsed = 0
    for epoch in history:
        require(type(epoch["updates"]) is int and epoch["updates"] == steps, "missing optimizer update")
        wall = number(epoch["wall_ms"], minimum=1e-6)
        elapsed += wall
        same(epoch["mean_step_ms"], wall / steps)
        require(number(epoch["next_ms"], minimum=1e-6) <= wall, "batch wait exceeds epoch")
        number(epoch["last_batch_loss"])
        number(epoch["validation_loss"])
        accuracy = number(epoch["accuracy"])
        require(accuracy <= 1 and float(accuracy * bench.HOLDOUT).is_integer(), "impossible accuracy")
        if target_ms is None and accuracy >= bench.TARGET:
            target_ms = elapsed
    if target_ms is None:
        require(row["train_ms_to_target"] is None, "unreached accuracy target")
    else:
        same(row["train_ms_to_target"], target_ms)
    require(
        number(row["first_step_ms"], minimum=1e-6) <= history[0]["wall_ms"], "first step exceeds epoch"
    )
    warm = sum(h["wall_ms"] for h in history[1:])
    same(row["warm_ms"], warm)
    same(row["samples_per_s"], 1000 * SAMPLES * (EPOCHS - 1) / warm)


def summarize(report, batch, groups):
    rates = report["samples_per_s"][str(batch)]
    require(set(rates) == set(bench.ROUTES), "missing or unexpected route summary")
    for route in bench.ROUTES:
        runs = [g[route] for g in groups]
        rates_per_seed = [r["samples_per_s"] for r in runs]
        same(rates[route], median(rates_per_seed))
        ratios = [g["axon"]["samples_per_s"] / g[route]["samples_per_s"] for g in groups]
        targets = [r["train_ms_to_target"] for r in runs if r["train_ms_to_target"] is not None]
        yield dict(
            device=report["device"],
            workers=report["arguments"]["workers"],
            batch=batch,
            route=route,
            seeds=len(groups),
            samples_per_s=median(rates_per_seed),
            paired_axon_over_route=median(ratios),
            axon_wins=sum(v > 1 for v in ratios),
            first_epoch_ms=median(r["history"][0]["wall_ms"] for r in runs),
            warm_epoch_ms=median(r["warm_ms"] / (EPOCHS - 1) for r in runs),
            next_ms=median(sum(e["next_ms"] for e in r["history"][1:]) / (EPOCHS - 1) for r in runs),
            peak_allocated_bytes=max(r["peak_allocated"] for r in runs),
            final_accuracy=median(r["history"][-1]["accuracy"] for r in runs),
            target_hits=len(targets),
            train_ms_to_target=median(targets) if len(targets) == len(runs) else None,
        )


def _verify(report):
    require(
        report["scope"] == "fixed_projection_for_pytorch_cuda_training"
        and report["validation_target"] == bench.TARGET,
        "different training contract",
    )
    require(
        all(type(report[k]) is str and report[k].strip() for k in ("device", "torch", "cuda", "numpy")),
        "missing device or software version",
    )
    args = report["arguments"]
    require(
        type(args) is dict
        and type(args["workers"]) is int
        and args["workers"] in (0, 2, 4)
        and args
        == dict(
            workers=args["workers"],
            seeds=len(SEEDS),
            batches=list(BATCHES),
            samples=SAMPLES,
            epochs=EPOCHS,
        )
        and all(
            type(x) is int for x in [args["epochs"], args["samples"], args["seeds"], *args["batches"]]
        ),
        "expected the complete training protocol",
    )
    require(set(report["samples_per_s"]) == {str(n) for n in BATCHES}, "incorrect batch summary")
    pairs = report["paired"]
    require(type(pairs) is list and len(pairs) == len(SEEDS) * len(BATCHES), "incorrect trial count")
    groups = {b: [] for b in BATCHES}
    seen = set()
    for group in pairs:
        batch, seed = group["batch"], group["seed"]
        require(
            type(batch) is int
            and batch in BATCHES
            and type(seed) is int
            and seed in SEEDS
            and (batch, seed) not in seen,
            "unknown or repeated batch/seed pair",
        )
        seen.add((batch, seed))
        require(group["fixture_sha256"] == fixture_digest(seed), "synthetic fixture mismatch")
        number(group["loader_first_pass_ms"], minimum=1e-6)
        runs = group["runs"]
        offset = seed - SEEDS.start
        require(
            type(runs) is list
            and tuple(r["route"] for r in runs) == bench.ROUTES[offset:] + bench.ROUTES[:offset],
            "incomplete or unbalanced routes",
        )
        for row in runs:
            check_run(row, batch)
        bench.check_matched(runs)
        groups[batch].append({r["route"]: r for r in runs})
    for field in ("audit_sha256", "weights_sha256"):
        require(len({p["runs"][0][field] for p in pairs}) == len(pairs), "reused training digest")
    return [row for batch in BATCHES for row in summarize(report, batch, groups[batch])]


def verify(report):
    """Validate one decoded report. Return ten summary rows or raise ValueError."""
    try:
        return _verify(report)
    except (KeyError, TypeError, OverflowError, IndexError) as exc:
        raise ValueError("malformed training report") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    rows = [r for path in parser.parse_args().reports for r in verify(json.loads(path.read_bytes()))]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
