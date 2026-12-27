"""Recompute this benchmark's tables from the recorded samples without a GPU."""
from collections import defaultdict
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
from benchmark_python import fingerprint
from benchmark_python_total import validate_total
from check_pool_scaling import validate as validate_pool


def require(condition, description):
    if not condition:
        raise ValueError(description)


def table(name, header, data):
    generated = io.StringIO()
    writer = csv.writer(generated, lineterminator="\n")
    writer.writerow(header.split())
    writer.writerows(data)
    path = ROOT / (name + ".csv")
    if "--check" in sys.argv:
        require(path.read_text() == generated.getvalue(), "changed table " + name)
    else:
        path.write_text(generated.getvalue())


def cases():
    with gzip.open(ROOT / "reuse.jsonl.gz", "rt") as file:
        records = [json.loads(line) for line in file]
    groups = defaultdict(list)
    for host, block, doc in records:
        a = doc["arguments"]
        count, ordinal = a["calls"], a["ordinal"]
        name = "legacy" if a["legacy"] else a["path"]
        require(doc["fingerprint"] == fingerprint(doc) and a["size"] == 128 and
                a["precision"] == 32 and [s["phase"] for s in doc["measured"]] == ["fresh","rebind"],
                "invalid reuse experiment")
        for s in doc["measured"]:
            samples = s["latency_ns"]["samples"]
            require(len(samples) == count and samples[0] == s["first_ns"] and
                    sum(samples[1:]) == s["remaining_ns"] and
                    s["total_ns"] >= sum(samples) + s["prepare_ns"] and
                    s["misses_1ms"] == sum(n > 1_000_000 for n in samples), "bad sample counts")
            plan = s["plan"]
            if name == "auto":
                require(plan["calibration_ordinal"] == ordinal and plan["calibration_revision"] == 1 and
                        plan["calibration_action"] == ("measured" if s["phase"] == "fresh" else "reused") and
                        (plan["calibration_ns"] == 0) == (s["phase"] == "rebind"), "bad reuse")
            if a["path"] in ("cuda","auto"):
                payload = 128**2 * 4 * count if s["actual"] == "cuda" else 0
                require(plan["h2d_bytes"] == payload * 2 and plan["d2h_bytes"] == payload and
                        plan["host_copy_bytes"] == payload * 3, "transfers")
            groups[host, ordinal, count, name, s["phase"]].append((block, s))
    require(len(records) == 124 and len(groups) == 128, "incomplete sweep")
    for key, group in sorted(groups.items()):
        expected = 6 if key[1] == 0 and key[2] == 1000 else 1
        require(sorted(i for i, _ in group) == list(range(1, expected+1)), "missing process")
        yield (*key, expected, *[median(s[k] for _, s in group) for k in ("prepare_ns", "total_ns")],
               sum(s["misses_1ms"] for _, s in group),
               "|".join(s["provider"] for _, s in sorted(group)))


def counters():
    doc = json.loads((ROOT / "counters.json").read_text())
    require(len(doc["measurements"]) == 192 and len(doc["plans"]) == 32, "PMU coverage")
    for i, plan in enumerate(doc["plans"]):
        rows = [r for r in doc["measurements"] if r["plan"] == i]
        require(sorted(r["repeat"] for r in rows) == list(range(6)), "PMU repetitions")
        for row in rows:
            require(len(row["events"]) == 6, "PMU events")
            for event in row["events"].values():
                require(event["status"] == "counted" and 0 < event["running_ns"] <= event["enabled_ns"]
                        and math.isclose(event["scaled"],
                                         event["raw"] * event["enabled_ns"] / event["running_ns"]),
                        "missing or inconsistent PMU reading")
        values = [median(r["events"][k]["scaled"] / r["iterations"] for r in rows)
                  for k in ("cycles", "instructions", "L1-dcache-loads", "L1-dcache-load-misses")]
        yield (plan["precision"], *plan["shape"], plan["request"], plan["provider"], plan["kernel"], *values)


def wide():
    groups = defaultdict(dict)
    with (ROOT / "wide.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(r[k] for k in ("bits","m","k","n","comparison"))
            pair = (int(r["pair"]), r["mode"])
            require(pair not in groups[key] and r["path"] ==
                    ("avx2_fma" if pair[1] == "baseline" else r["comparison"]), "invalid trial")
            groups[key][pair] = int(r["ns"])
    require(len(groups) == 42, "missing shapes")
    for key, rows in groups.items():
        require(len(rows) == 80, "incomplete pairs")
        yield (*key, *(median(rows[i, mode] for i in range(40)) for mode in ("baseline","trial")))


def totals():
    paths = sorted(ROOT.glob("total-*.json"))
    require(len(paths) == 4, "missing total-cost condition")
    for path in paths:
        doc = json.loads(path.read_text())
        require(validate_total(doc) == 216, "missing trials")
        for row in doc["summary"]:
            yield (doc["options"]["precision"], doc["options"]["cols"], row["calls"], row["path"],
                   row["first"]["total_ns"], row["reused"]["total_ns"])


if __name__ == "__main__":
    for target, expected in (("xeon", 72000), ("rt", 54000)):
        with (ROOT / (target+"-pool.csv")).open() as report, gzip.open(
                ROOT / (target+"-pool-samples.csv.gz"), "rt") as samples:
            require(validate_pool(report, samples)[1] == expected, "pool coverage")
    rt = json.loads((ROOT / "rt.json").read_text())
    require([s["guard_us"] for s in rt] == [0,100,100,0], "wrong RT schedule")
    for s in rt:
        require(s["rt_kernel"] and s["iterations"] == 100000 and s["period_ns"] == 1000000 and
                s["verified"] + s["skipped_releases"] + s["expired_before_submission"] +
                s["expired_before_dispatch"] == s["iterations"] and
                s["deadline_misses"] == s["iterations"] - s["on_time_verified"], "RT release accounting")
    table("reuse", "host ordinal calls request phase processes median_prepare_ns median_total_ns misses_1ms providers", cases())
    table("pmu", "bits m k n request provider kernel cycles instructions l1_loads l1_misses", counters())
    table("kernels", "bits m k n path avx2_median_ns avx512_median_ns", wide())
    table("totals", "bits n calls path first_ns rebound_ns", totals())
    print("Verified 124 device trials, 864 CPU trials, 192 counter intervals, 1680 pairs, 126000 bursts, 400000 releases")
