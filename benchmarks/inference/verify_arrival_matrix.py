#!/usr/bin/env python3
"""Check public fixed-arrival counts, scheduling limits and qualification decisions."""

import argparse
from itertools import product
import json
from pathlib import Path
import re

HEADER = dict(model_sha256="a9b863b3c38f99e337fc551510fcced1f1ed349f31bcdba85c0b4c9fa373e6d3",
              input_sha256="398e58a1e8821f4fb9be5be241a7b884c6a3ad68b2c9959796962271764260c0",
              reference_sha256="21c121bc4a20b78e3509032b9b34bc8a4ec43f719dc15aaa4ab390c6860c7dc9",
              samples=128, period_us=2000, concurrency=2, background_period_us=1000,
              min_background_per_second=500)
AXES = ("device", "deadline_us", "burst", "load")
CASES = set(product(("cpu", "sm86", "sm120"), (1000, 10000), (1, 2, 3), ("solo", "mixed")))
TIMES = ("p50_ns", "p95_ns", "p99_ns", "max_ns")
RESOURCES = ("chunk_bytes", "chunks_per_wait", "device_peak_bytes", "pinned_peak_bytes")


class InvalidMatrix(ValueError):
    """A diagnostic that does not include untrusted report text."""


def check(ok, field):
    if not ok:
        raise InvalidMatrix(field)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate key")
    return obj


def count(n):
    return type(n) is int and 0 <= n < 2**64


def confirmation(c, deadline, winner, background, device_type):
    check(c.keys() == {*TIMES, *RESOURCES, "rss_kib", "max_abs_error", "prepare_ns", "request_ns",
                       "deadline_miss", "worker_late", "background_within_window", "sms"}, "confirmation fields")
    check(all(count(c[k]) for k in (*TIMES, *RESOURCES, "rss_kib", "prepare_ns", "request_ns",
                                    "background_within_window")), "confirmation counts")
    ns = [c[k] for k in TIMES]
    check(0 < ns[0] and ns == sorted(ns) and ns[-1] < deadline, "confirmation latency")
    check(c["background_within_window"] == background, "confirmation background")
    # The post-qualification request can miss independently of the serving check.
    check(type(c["worker_late"]) is bool and min(c["prepare_ns"], c["request_ns"]) > 0 and
          c["deadline_miss"] is (c["request_ns"] >= deadline), "request")
    error = c["max_abs_error"]
    check(type(error) in (int, float) and 0 <= error < 2e-5 and c["rss_kib"] > 0, "error or RSS")
    chunk, credit, device, pinned = (c[k] for k in RESOURCES)
    if winner.startswith("cpu-"):
        check(c["sms"] is None and (chunk, credit, device, pinned) == (0, 1, 0, 0), "CPU resources")
    else:
        requested, actual, bulk, total = c["sms"]
        check(all(count(n) and n for n in c["sms"]) and requested == int(winner.split("-")[2])
              and actual >= requested and actual + bulk == total
              and total == {"sm86": 48, "sm120": 70}[device_type], "SM split")
        check(device and pinned and chunk == (256 if "-credit" in winner else 0)
              and credit == (4 if "-credit4" in winner else 1), "CUDA resources")


def verify(report):
    check(report.keys() == {*HEADER, "runs"} and all(type(report[k]) is type(v) and report[k] == v
          for k, v in HEADER.items()), "header")
    remaining, splits, samples = CASES.copy(), {}, HEADER["samples"]
    for row in report["runs"]:
        check(row.keys() == {*AXES, "selected", "qualified", "windows", "confirmation"}, "row fields")
        case = tuple(row[k] for k in AXES)
        device, deadline, burst, load = case
        check(count(burst) and count(deadline) and case in remaining, "duplicate or invalid case")
        remaining.remove(case)
        mixed = load == "mixed"
        full, partial = divmod(samples, burst)
        horizon = (full + bool(partial)) * HEADER["period_us"]
        offered = horizon // HEADER["background_period_us"] if mixed else 0
        minimum = HEADER["min_background_per_second"] * horizon if mixed else 0
        routes = {"cpu"}
        windows = row["windows"]
        if device != "cpu":
            routes = {name[:-3] for name in windows if re.fullmatch(r"cuda-green-[1-9][0-9]*-q1", name)}
            check(len(routes) == 2 and routes == splits.setdefault(device, routes.copy()), "split variants")
            if mixed:
                larger = max(routes, key=lambda name: int(name.split("-")[2]))
                routes.update({larger + "-credit1", larger + "-credit4"})
        check(windows.keys() == {f"{route}-q{q}" for route in routes for q in (1, 2)}, "candidates")
        winner = None
        for name, trials in windows.items():
            check(type(trials) is list and len(trials) in (4, 5), "window count")
            slots = int(name[-1])
            # All simultaneous requests are offered before collecting a ticket.
            capacity = full * min(slots, burst) + min(slots, partial)
            for misses, bg, passed in trials:
                check(count(misses) and samples - capacity <= misses <= samples
                      and count(bg) and bg <= offered
                      and type(passed) is bool, "window counts")
                if passed:
                    check(not misses and bg * 1_000_000 >= minimum, "missed target")
            if len(trials) == 5:
                check(all(w[2] for w in trials[:4]), "ineligible confirmation")
                if trials[-1][2]:
                    check(winner is None, "multiple winners")
                    winner = name
        check(row["qualified"] is (winner is not None) and row["selected"] == winner, "verdict")
        if winner:
            confirmation(row["confirmation"], deadline * 1000, winner, windows[winner][-1][1], device)
        else:
            check(row["confirmation"] is None, "unexpected confirmation")
    check(not remaining, "missing cases")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", nargs="?", type=Path, default=Path(__file__).with_name("arrivals-matrix.json"))
    try:
        verify(json.loads(cli.parse_args().file.read_bytes(), object_pairs_hook=unique))
    except InvalidMatrix as exc:
        cli.exit(1, f"Invalid arrival matrix ({exc})\n")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        cli.exit(1, "Invalid arrival matrix\n")
    print(f"Verified {len(CASES)} arrival cases")
