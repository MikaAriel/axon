#!/usr/bin/env python3
"""Validate axon_cuda_l2_bench CSV streams and summarize paired GPU measurements."""
import argparse
import csv
import gzip
import io
from pathlib import Path
import re
from statistics import median
import sys

PUBLISHED = Path(__file__).resolve().parents[1] / "benchmarks" / "gpu-policy-20261227" / "l2"
DEVICES = ("gb10", "a4000-0", "blackwell", "a4000-2")
HEADER = ("block,iteration,side,background_side,mode,initial_bytes,request_bytes,granted_bytes,"
          "window,setup_ns,wall_ns,target_event_ns,background_event_ns").split(",")
MODES = ("zero", "limit", "window", "both")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    require(re.fullmatch(r"0|[1-9][0-9]{0,18}", value), "expected a nonnegative integer")
    return int(value)


def rank(values, percent):
    return sorted(values)[(len(values) * percent + 99) // 100 - 1]


def delta(value, reference):
    return f"{100 * (value / reference - 1):.2f}" if reference else ""


def summarize(device, stream, calls, blocks, side):
    """Use the emitted order to reject truncated blocks, swaps and duplicate rows."""
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == HEADER, "unexpected L2 header")
    samples = {(bg, mode): [] for bg in (0, 4096) for mode in range(4)}
    controls = {}
    initial_limit = None
    for block in range(blocks):
        for mixed in (0, 1):
            bg = 4096 if mixed ^ (block & 1) else 0
            for step in range(4):
                mode = (step + block) % 4
                wall, target, background = [], [], []
                for iteration in range(calls):
                    row = next(reader, None)
                    require(row is not None and len(row) == len(HEADER), f"missing data at {reader.line_num}")
                    values = [integer(v) for v in row]
                    where = f"{device} line {reader.line_num}"
                    require(values[:5] == [block, iteration, side, bg, mode], f"{where} invalid sample order")
                    initial, request, granted, window, setup, elapsed, event, other = values[5:]
                    if initial_limit is None:
                        initial_limit = initial
                    require(initial == initial_limit, f"{where} initial limit changed")
                    require(window == mode >> 1, f"{where} window mode mismatch")
                    require((0 < request <= 4 * side * side) if mode & 1 else request == 0,
                            f"{where} limit request mismatch")
                    # Driver rounding is legal. Keep the actual grant and only
                    # compare a window pair at equal observed set-aside.
                    prior = controls.setdefault(mode & 1, (request, granted))
                    require(prior == (request, granted), f"{where} inconsistent limit pair")
                    if iteration == 0:
                        setup_ns = setup
                    require(setup == setup_ns and setup > 0, f"{where} invalid group setup")
                    require(elapsed > 0 and event > 0 and bool(other) == bool(bg),
                            f"{where} invalid wall or event time")
                    wall.append(elapsed)
                    target.append(event)
                    background.append(other)
                samples[bg, mode].append(dict(
                    setup_ns=setup_ns, total_ns=sum(wall) + setup_ns,
                    wall_p50_ns=rank(wall, 50), wall_p99_ns=rank(wall, 99),
                    target_event_p50_ns=rank(target, 50), target_event_p99_ns=rank(target, 99),
                    background_event_p50_ns=rank(background, 50), background_event_p99_ns=rank(background, 99),
                    misses=sum(t > 1_000_000 for t in wall)))
    require(next(reader, None) is None, "unexpected trailing L2 data")

    def middle(group, key):
        return median(entry[key] for entry in group)

    for (bg, mode), group in samples.items():
        baseline = samples[bg, 0]
        ref = samples[bg, mode & 1]
        current = {key: middle(group, key) for key in group[0] if key != "misses"}
        request, granted = controls[mode & 1]
        wins = sum(a["total_ns"] < b["total_ns"] for a, b in zip(group, baseline))
        yield dict(device=device, side=side, background_side=bg, mode=MODES[mode], calls=calls, blocks=blocks,
                   initial_bytes=initial_limit, request_bytes=request, granted_bytes=granted,
                   **{key: f"{value:.1f}" for key, value in current.items()},
                   over_1ms=sum(entry["misses"] for entry in group),
                   wins_vs_zero=wins if mode else "",
                   total_vs_zero_pct=delta(current["total_ns"], middle(baseline, "total_ns")),
                   p99_vs_zero_pct=delta(current["wall_p99_ns"], middle(baseline, "wall_p99_ns")),
                   background_p50_vs_zero_pct=delta(current["background_event_p50_ns"],
                                                    middle(baseline, "background_event_p50_ns")),
                   window_vs_same_limit_pct=delta(current["total_ns"], middle(ref, "total_ns")) if mode & 2 else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", metavar="NAME=PATH",
                        help="CSV or CSV.gz for one GPU, repeat as needed. Defaults to the published set.")
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--side", type=int, default=1024)
    parser.add_argument("--verify", type=Path, metavar="SUMMARY", help="require byte-identical output")
    args = parser.parse_args()
    if not (1 <= args.calls <= 100000 and 1 <= args.blocks <= 100 and 128 <= args.side <= 4096):
        parser.error("out-of-range benchmark settings")
    inputs = args.input or [f"{name}={PUBLISHED / (name + '.csv.gz')}" for name in DEVICES]
    names = set()
    rows = []
    for source in inputs:
        name, sep, path = source.partition("=")
        if not sep or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", name) or name in names:
            parser.error("expected a distinct device name and file path")
        names.add(name)
        read = gzip.open if path.endswith(".gz") else open
        with read(path, "rt", encoding="ascii", newline="") as stream:
            rows.extend(summarize(name, stream, args.calls, args.blocks, args.side))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = output.getvalue().encode("ascii")
    if args.verify:
        require(args.verify.read_bytes() == data, "L2 summary differs from raw samples")
        print(f"verified {len(rows)} conditions, {len(rows) * args.calls * args.blocks} measurements")
    else:
        sys.stdout.buffer.write(data)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, EOFError, csv.Error) as exc:
        sys.exit(f"L2 validation failed: {exc}")
