"""Validate DIR/<device>-row-{1,2,3}.jsonl.gz and emit held-out CSV.

    python3 -B tools/verify_heterogeneous.py DIR [--device gb10] [--comparisons]

Validate all arms and reselect each session from training data before reporting.
All p50/p99 statistics use nearest ranks. The main table pools 3 x 112 held-out
calls per arm. Setup, initialization and first-call times are session medians.
W bytes describe the full matrix, weight_upload_bytes the initial GPU upload.
The GDR payload is included in H2D. Pinned storage is included in host bytes.

Comparisons rank fixed arms by pooled held-out p50 (p99 breaks ties). These
winners are retrospective. Chosen results pool each session's train-selected
arm, in session order. session_median columns are medians of the three session
quantiles. Reductions use the single-device winner's corresponding pooled
quantile as denominator. A 20 percent reduction exactly does not pass >20%.
Overlap counts refer to separate instrumented traces. This checker cannot
verify hardware identity, independent processes or individual output vectors.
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
SHAPES = ((65536, 3, 1), (65536, 16, 1), (8192, 128, 1), (2048, 512, 1),
          (4096, 32, 8), (512, 256, 64), (1024, 64, 32))
CASES = [(bits, *shape, bound) for bits in (32, 64) for shape in SHAPES for bound in (0, 1)]
CPU = ("cpu", "blas")
GPU = ("dma", "mapped", "gdr", "lt")
HYBRID = ("h8", "h4", "h2", "h34", "worker", "hm", "hb")
ARMS = CPU + GPU + HYBRID + ("serial",)
TRAIN, HOLD, TRACES = 48, 112, 4
INTS = """session bits m k n bound cpu_rows chosen init phase calibration_ns setup first host device pinned
          physical allocations weight h2d d2h local mapped gdr fences peak rss_kib free_device""".split()
FIELDS = set(INTS) | {"arm", "kernel", "max_error", "train", "hold", "order", "traces"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate JSON key")
    return row


def unsigned(n):
    return type(n) is int and 0 <= n < 2**64


def rank(values, percentile):
    return sorted(values)[(percentile * len(values) - 1) // 100]


def select(group):
    """Mirror axon::hetero::select. Scale costs by 1000 for integer comparisons."""
    def stats(r):
        p50, p99 = rank(r["train"], 50), rank(r["train"], 99)
        return p50, p99, 800 * p50 + 200 * p99 + r["setup"]

    # Preserve file order on tied costs. Serial is a diagnostic control.
    scores = {a: stats(r) for a, r in group.items() if a != "serial"}
    single = min((a for a in scores if a in CPU + GPU), key=lambda a: scores[a][2])
    p50, p99, cost = scores[single]
    eligible = [a for a, (p, t, c) in scores.items()
                if a in HYBRID and p < p50 and t <= p99 and 100 * c < 95 * cost]
    return min(eligible, key=lambda a: scores[a][2], default=single)


def check_trace(trace, arm):
    require(type(trace) is list and len(trace) == 8 and all(map(unsigned, trace)), "invalid trace")
    cb, ce, sb, se, done, join, gpu_ns, overlap = trace
    require(cb <= ce <= join and sb <= se <= done <= join and join > 0, "out-of-order timestamps")
    require((ce > cb if arm not in GPU else cb == ce == 0), "unexpected CPU interval")
    require((gpu_ns > 0 if arm not in CPU else sb == se == done == gpu_ns == 0), "unexpected GPU interval")
    if arm == "serial":
        require(done <= cb, "serial CPU started before GPU completion")
    elif arm in HYBRID and arm != "worker":
        require(se <= cb and ce <= done, "unexpected hybrid scheduling")
    before, after = max(0, cb - sb), max(0, done - ce)
    expected = min(ce - cb, max(0, gpu_ns - before - after))
    require(overlap == expected, "invalid conservative overlap")


def payload(case, arm):
    bits, m, k, n, bound = case
    if arm in CPU:
        cpu = m
    elif arm in GPU:
        cpu = 0
    else:
        cpu = {"h8": m // 8, "h2": m // 2, "h34": 3 * m // 4}.get(arm, m // 4)
    gpu = m - cpu
    unit = bits // 8
    x, y, gpu_y = k * n * unit, m * n * unit, gpu * n * unit
    host = x + y + m * k * unit
    weight = gpu * k * unit
    mapped = arm in ("mapped", "hm")
    gpu_input = 131071 if arm == "gdr" else x
    device = weight + (4 << 20) + (0 if mapped else gpu_input + gpu_y) if gpu else 0
    return dict(cpu_rows=cpu, host=host, device=device, physical=host + device,
                pinned=x + y + weight if gpu else 0,
                allocations=2 + int(bool(cpu)) + ((3 if mapped else 5) if gpu else 0),
                weight=weight, local=x + gpu_y if gpu and not bound else 0,
                h2d=x if gpu and not mapped else 0, d2h=gpu_y if not mapped else 0,
                mapped=x + gpu_y if mapped else 0, gdr=x if arm == "gdr" else 0,
                fences=int(bool(gpu)))


def check(row, session):
    require(type(row) is dict and row.keys() == FIELDS, "unexpected fields")
    for name in INTS:
        require(unsigned(row[name]), "invalid " + name)
    case = tuple(row[k] for k in ("bits", "m", "k", "n", "bound"))
    arm = row["arm"]
    require(case in CASES and arm in ARMS, "unknown shape or arm")
    require(row["session"] == session and row["chosen"] in (0, 1), "wrong session or choice")
    kernel = row["kernel"]
    require(type(kernel) is str and 0 < len(kernel) < 256 and kernel.isprintable()
            and (kernel[0].isalnum() or kernel[0] == "_"), "bad kernel")
    require(row["phase"] == (row["bound"] ^ (session % 2)), "wrong binding phase")
    require(row["init"] and row["setup"] and row["first"] and row["peak"] >= row["physical"],
            "invalid init, setup or peak")
    for key, expected in payload(case, arm).items():
        require(row[key] == expected, f"{case} {arm}: {key} {row[key]} != {expected}")
    error = row["max_error"]
    # Both operands have magnitude <= 1. Individual reference values
    # are unavailable here, so only the outer tolerance envelope is testable.
    bits, _, k, n, _ = case
    limit = 2e-4 + 1e-4 * k if bits == 32 else 2e-11 * (1 + k)
    require(type(error) in (int, float) and 0 <= error <= limit * (1 + 1e-14), "invalid output error")
    require(arm != "gdr" or k * n * (bits // 8) <= 65536, "oversized GDR payload")
    for name, length in (("train", TRAIN), ("hold", HOLD), ("order", TRAIN + HOLD)):
        values = row[name]
        require(type(values) is list and len(values) == length and
                all(unsigned(x) and (x > 0 or name == "order") for x in values), "invalid " + name)
    require(type(row["traces"]) is list and len(row["traces"]) == TRACES, "missing traces")
    for trace in row["traces"]:
        check_trace(trace, arm)
    return case, arm


def check_group(group, case, device):
    required = {"cpu", "dma", "h8", "h4", "h2", "h34", "worker", "serial"}
    if device != "gb10":
        required.update(("blas", "hb"))
    if case[3] > 1:
        required.add("lt")
    if "mapped" in group or "hm" in group:
        require(device == "gb10", f"{case}: mapped memory on a discrete device")
        required.update(("mapped", "hm"))
    if "gdr" in group:
        required.add("gdr")
    require(group.keys() == required, f"{case}: missing or unexpected {sorted(required ^ group.keys())}")
    for field in ("calibration_ns", "peak", "rss_kib", "free_device"):
        require(len({r[field] for r in group.values()}) == 1, f"{case}: inconsistent {field}")
    sample = group["cpu"]
    require(sample["calibration_ns"] >= sum(sum(r["train"]) for r in group.values()),
            f"{case}: calibration shorter than training calls")
    require(sample["peak"] >= sum(r["physical"] for r in group.values()), f"{case}: low aggregate peak")
    positions = list(range(len(group)))
    for i in range(TRAIN + HOLD):
        require(sorted(r["order"][i] for r in group.values()) == positions,
                f"{case}: wrong paired order at call {i}")
    actual = [a for a, r in group.items() if r["chosen"]]
    expected = select(group)
    require(actual == [expected], f"{case}: recorded choice {actual}, training selected {expected}")


def read_session(path, device, session):
    groups = {case: {} for case in CASES}
    number = 0
    try:
        with gzip.open(path, "rb") as f:
            while line := f.readline(32769):
                number += 1
                require(len(line) <= 32768, "oversized record")
                row = json.loads(line.decode("utf-8"), object_pairs_hook=unique)
                case, arm = check(row, session)
                require(arm not in groups[case], f"duplicate {case} {arm}")
                groups[case][arm] = row
        for case, group in groups.items():
            check_group(group, case, device)
        for case, group in groups.items():
            if case[-1]:
                continue
            other = groups[(*case[:-1], 1)]
            require(list(group) == list(other), f"{case}: plan order changed between phases")
            for arm, row in group.items():
                for name in ("setup", "init", "peak", "free_device", "kernel"):
                    require(row[name] == other[arm][name], f"{case} {arm}: {name} changed between phases")
        require(len({"mapped" in group for group in groups.values()}) == 1,
                "mapping support changed within one engine")
        for cpu_only in (True, False):
            initial = {r["init"] for g in groups.values() for a, r in g.items() if (a in CPU) == cpu_only}
            require(len(initial) == 1, "engine initialization changed within session")
        return groups
    except (ValueError, RecursionError, OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"{path.name}:{number}: {exc}") from exc


def times(rows):
    calls = [ns for row in rows for ns in row["hold"]]
    return dict(p50_ns=rank(calls, 50), p99_ns=rank(calls, 99), max_ns=max(calls),
                mean_ns=round(sum(calls) / len(calls), 3),
                session_median_p50_ns=median(rank(row["hold"], 50) for row in rows),
                session_median_p99_ns=median(rank(row["hold"], 99) for row in rows))


def summarize(key, arm, rows):
    traces = [t for row in rows for t in row["traces"]]
    result = dict(**key, arm=arm, cpu_rows=rows[0]["cpu_rows"],
                  kernel="|".join(sorted({row["kernel"] for row in rows})),
                  held_n=len(rows) * HOLD, **times(rows),
                  init_ns=median(row["init"] for row in rows),
                  setup_ns=median(row["setup"] for row in rows),
                  calibration_ns=median(row["calibration_ns"] for row in rows),
                  first_ns=median(row["first"] for row in rows),
                  chosen_count=sum(row["chosen"] for row in rows),
                  w_bytes=key["m"] * key["k"] * (key["bits"] // 8),
                  weight_upload_bytes=rows[0]["weight"], allocations=rows[0]["allocations"],
                  fences=rows[0]["fences"])
    for field in ("host", "device", "pinned", "physical", "local", "h2d", "d2h", "mapped", "gdr"):
        result[field + "_bytes"] = rows[0][field]
    return dict(**result, peak_bytes=max(r["peak"] for r in rows),
                max_rss_kib=max(r["rss_kib"] for r in rows),
                min_free_device_bytes=min(r["free_device"] for r in rows),
                max_error=max(r["max_error"] for r in rows), trace_count=len(traces),
                positive_overlap_count=sum(t[7] > 0 for t in traces),
                overlap_lower_p50_ns=rank([t[7] for t in traces], 50))


def compare(key, arms):
    metrics = {a: times(rows) for a, rows in arms.items() if a != "serial"}
    result = dict(**key, held_n=len(SESSIONS) * HOLD)
    winners = {}
    for label, candidates in (("cpu", CPU), ("gpu", GPU), ("single", CPU + GPU), ("hybrid", HYBRID)):
        best = min((a for a in candidates if a in metrics),
                   key=lambda a: (metrics[a]["p50_ns"], metrics[a]["p99_ns"]))
        result[label + "_arm"] = best
        winners[label] = metrics[best]
    chosen = [next(rows[i] for rows in arms.values() if rows[i]["chosen"]) for i in range(len(SESSIONS))]
    result["chosen_arms"] = "|".join(row["arm"] for row in chosen)
    result["chosen_hybrid_count"] = sum(row["arm"] in HYBRID for row in chosen)
    winners["chosen"] = times(chosen)
    for label, stats in winners.items():
        for field, value in stats.items():
            result[label + "_" + field] = value
    for label in ("hybrid", "chosen"):
        for q in ("p50", "p99"):
            baseline, actual = (winners[name][q + "_ns"] for name in ("single", label))
            prefix = label + "_" + q
            result[prefix + "_reduction_pct"] = round(100 * (baseline - actual) / baseline, 5)
            result[prefix + "_gt20"] = int(5 * actual < 4 * baseline)
        result[label + "_both_gt20"] = result[label + "_p50_gt20"] * result[label + "_p99_gt20"]
    return result


def verify(directory, devices, comparisons):
    expected = {f"{d}-row-{s}.jsonl.gz" for d in devices for s in SESSIONS}
    actual = {p.name for p in directory.glob("*-row-*.jsonl.gz")
              if devices == DEVICES or p.name.split("-row-")[0] in devices}
    require(actual == expected, "missing or unexpected captures: " + ", ".join(sorted(actual ^ expected)))
    results, seen = [], {}
    for device in devices:
        sessions = []
        for session in SESSIONS:
            path = directory / f"{device}-row-{session}.jsonl.gz"
            groups = read_session(path, device, session)
            fingerprint = tuple(tuple(groups[c][a]["hold"]) for c in CASES for a in sorted(groups[c]))
            require(fingerprint not in seen, f"{path.name} duplicates held-out samples of {seen.get(fingerprint)}")
            seen[fingerprint] = path.name
            sessions.append(groups)
        for case in CASES:
            key = dict(zip(("device", "bits", "m", "k", "n", "bound"), (device, *case)))
            require(all(s[case].keys() == sessions[0][case].keys() for s in sessions),
                    f"{device} {case}: arm coverage changed between sessions")
            arms = {a: [s[case][a] for s in sessions] for a in ARMS if a in sessions[0][case]}
            if comparisons:
                results.append(compare(key, arms))
            else:
                results.extend(summarize(key, a, rows) for a, rows in arms.items())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--comparisons", action="store_true")
    args = parser.parse_args()
    try:
        rows = verify(args.directory, (args.device,) if args.device else DEVICES, args.comparisons)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
