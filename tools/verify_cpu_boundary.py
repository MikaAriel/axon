"""Verify CPU wheel measurements without importing AXON or NumPy.

    python3 tools/verify_cpu_boundary.py results
    python3 tools/verify_cpu_boundary.py results --check

Only base-*.jsonl and candidate-*.jsonl (optionally .gz) under the input
directory are considered. Use a separate directory per comparison. The default
output is boundary.csv there. Provide --collector if the original collector
is stored elsewhere. The CSV records every input row's canonical hash.

Quantiles use nearest rank over all timed calls, including the first call.
At N=1 each quantile is that one observation. total_ns adds plan/setup time
once. Copy columns model the explicit payload of each call, excluding setup,
kernel reads/writes and any provider-internal workspace. fresh_outputs counts
distinct allocations observed via output identity by the collector. This
checks recorded verification counts and roles, not the unavailable matrices.
"""
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
from pathlib import Path
import re

CASES = {"small": [256, 3, 1], "square": [128, 128, 128],
         "frame": [94240, 7, 32, 7], "large": [1148550, 7, 32, 7]}
ROLES = ("base", "candidate")
MODES = ("numpy", "native", "expr", "bound")
CALLS = (1, 8, 32, 1000)
THREADS = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
FIELDS = set("""schema extension script runtime python numpy threads affinity scheduler case
                shape bits seed mode fresh calls setup_ns ns verified fresh_outputs
                input_copy_model output_copy_model selection alignment rss_high_water_kib""".split())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "duplicate JSON key")
    return obj


def check(row, role, script, *, direct_base=False):
    require(type(row) is dict and set(row) == FIELDS, "unexpected measurement fields")
    for key in ("schema", "bits", "calls", "setup_ns", "verified", "rss_high_water_kib",
                "input_copy_model", "output_copy_model", "fresh_outputs", "seed", "scheduler"):
        require(type(row[key]) is int and row[key] >= 0, "invalid " + key)
    mode, bits, case, calls, fresh = (row[k] for k in ("mode", "bits", "case", "calls", "fresh"))
    require(row["schema"] == 1 and case in CASES and mode in MODES and
            bits in (32, 64) and calls in CALLS and type(fresh) is bool, "unknown workload")
    shape = CASES[case]
    require(row["shape"] == shape and all(type(n) is int for n in row["shape"]), "wrong shape")
    require(row["script"] == script, "collector SHA-256 mismatch")
    for key in ("runtime", "extension"):
        require(re.fullmatch("[a-f0-9]{64}", row[key]), "invalid " + key + " SHA-256")
    require(all(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+[a-zA-Z0-9.+_-]*", row[key])
                for key in ("python", "numpy")), "missing version")
    affinity = row["affinity"]
    require(row["threads"] == THREADS and type(affinity) is list and len(affinity) == 1
            and type(affinity[0]) is int and affinity[0] >= 0, "expected a single thread and CPU")
    unit = bits // 8
    alignment = row["alignment"]
    require(type(alignment) is list and len(alignment) == len(shape) and
            all(type(offset) is int and 0 <= offset < 64 and offset % unit == 0 for offset in alignment),
            "wrong operand alignment")
    times = row["ns"]
    require(type(times) is list and len(times) == calls == row["verified"]
            and all(type(v) is int and v > 0 for v in times)
            and row["setup_ns"] > 0 and row["rss_high_water_kib"] > 0,
            "incomplete timings or output checks")
    require(row["fresh_outputs"] == (calls if fresh else 0), "wrong result ownership")
    selection = row["selection"]
    require(type(selection) is dict, "expected a plan selection")
    if mode in ("numpy", "native"):
        require(not selection, "unexpected plan")
    elif mode == "bound":
        require(selection.get("method") in ("prepared", "direct") and selection.get("device") == "cpu"
                and all(type(v) is str and v for v in selection.values())
                and {"provider", "reason", "kernel"} <= selection.keys(), "wrong bound CPU path")
    else:
        require(selection.get("device") == "cpu" and selection.get("method") == "expression"
                and selection.get("reason") == "explicit"
                and selection.get("direct_cpu", False) is (role == "candidate" or direct_base),
                "wrong CPU expression path for " + role)
    staged = mode == "expr" and role == "base" and not direct_base
    read = unit * sum(a*b for a, b in zip(shape, shape[1:])) if staged else 0
    written = unit * shape[0] * shape[-1] if staged or (mode == "bound" and fresh) else 0
    require((row["input_copy_model"], row["output_copy_model"]) == (read, written),
            "inconsistent copy model")
    return role, case, bits, mode, calls, fresh


def summarize(key, row):
    role, case, bits, mode, calls, fresh = key
    shape = CASES[case]
    ns = sorted(row["ns"])
    selection = row["selection"]
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    total = sum(ns)
    read, written = row["input_copy_model"], row["output_copy_model"]
    return dict(role=role, case=case, m=shape[0], k=shape[1], hidden=shape[2] if len(shape) == 4 else "",
                n=shape[-1], bits=bits, mode=mode, calls=calls, fresh=int(fresh), seed=row["seed"],
                verified=row["verified"], fresh_outputs=row["fresh_outputs"], setup_ns=row["setup_ns"],
                first_ns=row["ns"][0], p50_ns=ns[(500*calls-1)//1000],
                p95_ns=ns[(950*calls-1)//1000], p99_ns=ns[(990*calls-1)//1000],
                p999_ns=ns[(999*calls-1)//1000], max_ns=ns[-1], execution_ns=total,
                total_ns=row["setup_ns"]+total, input_copy_model=read, output_copy_model=written,
                total_copy_model_bytes=(read+written)*calls, rss_high_water_kib=row["rss_high_water_kib"],
                method=selection.get("method", ""), provider=selection.get("provider", ""),
                kernel=selection.get("kernel", ""), direct_cpu=int(selection.get("direct_cpu", False)),
                reason=selection.get("reason", ""), cpu=row["affinity"][0], scheduler=row["scheduler"],
                alignment_mod_64=" ".join(map(str, row["alignment"])), python=row["python"],
                numpy=row["numpy"], extension=row["extension"], runtime=row["runtime"],
                script=row["script"], row_sha256=hashlib.sha256(canonical).hexdigest())


def records(directory, script):
    data, identities, environments = {}, {}, set()
    for path in sorted(directory.iterdir()):
        name = path.name
        role = name.partition("-")[0]
        if role not in ROLES or not name.startswith(role+"-") or not name.endswith((".jsonl", ".jsonl.gz")):
            continue
        if "provider" in name:
            continue
        reader = gzip.open if name.endswith(".gz") else open
        with reader(path, "rt", encoding="utf-8") as stream:
            number = 0
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line, object_pairs_hook=unique)
                    key = check(row, role, script)
                    require(key not in data, f"duplicate condition {key}")
                    pair = row["extension"], row["runtime"]
                    require(identities.setdefault(role, pair) == pair, "mixed wheel or runtime for " + role)
                    environments.add((row["python"], row["numpy"], row["seed"], row["scheduler"]))
                    require(len(environments) == 1, "mixed versions, input seeds or scheduling policy")
                    data[key] = summarize(key, row)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{name} line {number} - {error}") from error
            require(number > 0, f"empty file {name}")
    expected = set(itertools.product(ROLES, CASES, (32, 64), MODES, CALLS, (False, True)))
    missing = sorted(expected - data.keys())
    require(not missing, f"{len(missing)} missing required conditions, first ten {missing[:10]}")
    require(all(len(set(pair)) == 2 for pair in zip(*identities.values())),
            "base and candidate need distinct extensions and runtime files")
    rows = [data[key] for key in sorted(data)]
    return rows, dict(conditions=len(rows), calls=sum(row["calls"] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--collector", type=Path,
                        default=Path(__file__).with_name("benchmark_cpu_boundary.py"))
    parser.add_argument("--output", "--csv", type=Path)
    parser.add_argument("--check", action="store_true", help="compare an existing CSV byte for byte")
    args = parser.parse_args()
    target = args.output or args.directory/"boundary.csv"
    try:
        rows, report = records(args.directory, hashlib.sha256(args.collector.read_bytes()).hexdigest())
        body = io.StringIO(newline="")
        writer = csv.DictWriter(body, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        payload = body.getvalue().encode()
        if args.check:
            require(target.read_bytes() == payload, "summary CSV does not match raw measurements")
        else:
            with target.open("xb") as stream:
                stream.write(payload)
    except (ValueError, OSError, EOFError) as error:
        parser.error(str(error))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
