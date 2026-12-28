"""Validate the two-worker shard captures offline and emit CSV after all pass.

    python3 -B tools/verify_shard_peer.py benchmarks/heterogeneous-20261228/peer

pair-all pools the 96 call times and raw RTT/probe samples. Its setup, total
and effective upload rate are medians of three session values. Fallback has
two sequential calls on worker 0. Missing worker 1 measurements stay blank.
The captures retain a reference sum and a success declaration, not the full
output vectors. Host identity and transport authentication require launch logs.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

PAIRS = ("pair-1", "pair-2", "pair-3")
ROWS, COLS = 128, 256
SIZE = ROWS * COLS
KERNELS = ("gemv_avx2_fma", "gemv_neon")
CAPABILITIES = dict(cpu=True, nccl=False, nixl=False, gpudirect=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def fields(obj, expected, extra=""):
    require(type(obj) is dict and obj.keys() == expected.keys() | set(extra.split()), "wrong fields")
    for key, value in expected.items():
        require(type(obj[key]) is type(value) and obj[key] == value, "unexpected " + key)


def vector(values, count, name):
    require(type(values) is list and len(values) == count, "wrong length for " + name)


def timing(value):
    require(type(value) is int and 0 < value < 2**63, "invalid time")
    return value


def reference_sum():
    matrix = random.Random(42).randbytes(2 * SIZE)
    return sum(value * (1 + (i % COLS) % 13) for i, value in enumerate(matrix))


def profile(p, index):
    fields(p, dict(kernel=KERNELS[index], probe_bytes=SIZE),
           "startup_ns rtt_ns probe_ns sample_gemv_ns bytes_per_second verified")
    fields(p["verified"], CAPABILITIES)
    elapsed = timing(p["startup_ns"])
    for key, count in (("rtt_ns", 5), ("probe_ns", 3), ("sample_gemv_ns", 3)):
        vector(p[key], count, key)
        elapsed += sum(map(timing, p[key]))
    bw = p["bytes_per_second"]
    require(type(bw) is float and math.isclose(bw, SIZE * 1e9 / median(p["probe_ns"]),
                                               rel_tol=1e-12), "invalid probe throughput")
    return elapsed


def placement(plan, i, profiles):
    # The second input is staged locally only after a failed peer preflight.
    worker = i if profiles[1] else 0
    costs = {}
    for j, p in enumerate(profiles):
        if p is None:
            continue
        payload = ROWS * 4 + (0 if i == j else SIZE)
        costs[j] = (median(p["sample_gemv_ns"]) + (1 if i == j else 2) * median(p["rtt_ns"])
                    + payload * 1e9 / p["bytes_per_second"])
    advised = min(costs, key=costs.get)
    # C++ stream output rounds each estimate to six significant digits.
    fields(plan, dict(first_row=i * ROWS, rows=ROWS, worker=worker, resident=i == worker,
                      payload_bytes=ROWS * 4 + (0 if i == worker else SIZE),
                      estimated_ns=float(format(costs[worker], ".6g")), may_stage_worker=advised,
                      may_stage_estimated_ns=float(format(costs[advised], ".6g"))))


def check(row, fallback, expected_sum):
    repeats = 8 if fallback else 32
    fields(row, dict(schema="axon-shard-1", transport="caller_stdio", endpoint="LocalPeer",
                     operation="axon_math_gemv_f32", shape=[2 * ROWS, COLS], version=1,
                     placement="resident_only", repeats=repeats, status="verified",
                     fallback="peer_unavailable_before_run" if fallback else None,
                     verified_rows_per_repeat=2 * ROWS, output_sum=expected_sum),
           "profiles stage_ns plan setup_ns samples setup_and_runs_ns")
    require(all(type(n) is int for n in row["shape"]), "invalid shape")
    for key in ("profiles", "stage_ns", "plan"):
        vector(row[key], 2, key)
    profiles = row["profiles"]
    require((profiles[1] is None) == fallback, "wrong peer presence")
    setup = sum(map(timing, row["stage_ns"])) + profile(profiles[0], 0)
    if not fallback:
        setup += profile(profiles[1], 1)
    require(timing(row["setup_ns"]) >= setup, "setup shorter than recorded steps")
    for i, plan in enumerate(row["plan"]):
        placement(plan, i, profiles)

    vector(row["samples"], repeats, "samples")
    dispatches = [0, 0]
    elapsed = row["setup_ns"]
    for seq, sample in enumerate(row["samples"], 1):
        fields(sample, dict(sequence=seq), "wall_ns shards")
        vector(sample["shards"], 2, "shards")
        wall = timing(sample["wall_ns"])
        elapsed += wall
        for i, shard in enumerate(sample["shards"]):
            owner = row["plan"][i]["worker"]
            dispatches[owner] += 1
            fields(shard, dict(shard=i, local_peer_dispatches=dispatches[owner]), "wall_ns local_peer_ns")
            require(timing(shard["local_peer_ns"]) <= timing(shard["wall_ns"]) <= wall,
                    "inconsistent worker latency")
        if fallback:
            require(sum(s["wall_ns"] for s in sample["shards"]) <= wall, "sequential latency")
    require(timing(row["setup_and_runs_ns"]) >= elapsed, "total shorter than setup plus runs")


def summarize(label, rows):
    samples = [s for row in rows for s in row["samples"]]
    times = sorted(s["wall_ns"] for s in samples)
    summary = dict(session=label, status=rows[0]["status"], fallback=rows[0]["fallback"] or "none",
                   sessions=len(rows), n=len(times), wall_ns_median=median(times),
                   wall_ns_p95=times[(95 * len(times) - 1) // 100], wall_ns_max=times[-1],
                   setup_ns_median=median(r["setup_ns"] for r in rows),
                   setup_and_runs_ns_median=median(r["setup_and_runs_ns"] for r in rows),
                   output_sum=rows[0]["output_sum"])
    for i in range(2):
        summary[f"shard{i}_worker"] = rows[0]["plan"][i]["worker"]
        summary[f"shard{i}_local_peer_ns_median"] = median(s["shards"][i]["local_peer_ns"] for s in samples)
        profiles = [row["profiles"][i] for row in rows if row["profiles"][i]]
        prefix = f"worker{i}_"
        summary[prefix + "kernel"] = profiles[0]["kernel"] if profiles else None
        for key in ("rtt_ns", "probe_ns"):
            summary[prefix + key + "_median"] = median(v for p in profiles for v in p[key]) if profiles else None
        summary[prefix + "bytes_per_second_median"] = (
            median(p["bytes_per_second"] for p in profiles) if profiles else None)
    return summary


def verify(directory):
    labels = (*PAIRS, "fallback")
    require({p.name for p in directory.glob("*.json")} == {label + ".json" for label in labels},
            "missing or unexpected captures")
    records, seen = {}, set()
    expected_sum = reference_sum()
    for label in labels:
        path = directory / (label + ".json")
        try:
            with path.open("rb") as f:
                data = f.read(65537)
            require(len(data) <= 65536, "oversized capture")
            row = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
            check(row, label == "fallback", expected_sum)
            signature = tuple(s["wall_ns"] for s in row["samples"])
            require(signature not in seen, "duplicate session timings")
            seen.add(signature)
            records[label] = row
        except (ValueError, OverflowError, RecursionError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return [summarize(k, [records[k]]) for k in PAIRS] + [
        summarize("pair-all", [records[k] for k in PAIRS]), summarize("fallback", [records["fallback"]])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    try:
        rows = verify(parser.parse_args().directory)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
