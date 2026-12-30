"""Recompute every scheduled denominator and the published pooled percentiles."""
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / 'python'))
from axon_db_path import verify


def pct(x, permille):
    return sorted(x)[(len(x) * permille - 1) // 1000] if x else 0


def measurements(path):
    runs = verify([path], paired=True)
    index = {r["run"]: r["route"] for r in runs}
    data = {r: [] for r in index.values()}
    with gzip.open(path, "rt") as src:
        for line in src:
            row = json.loads(line)
            if row["kind"] == "cycle":
                data[index[row["run"]]].append(row)
    for route, rows in data.items():
        group = [r for r in runs if r["route"] == route]
        good = [r for r in rows if r["state"] == "consumed"]
        latency = [r["e2e_ns"] for r in good]
        yield dict(case=path.name.split('.')[0], route=route, runs=len(group), offered=len(rows),
                   delivered=sum(r["delivered"] for r in group),
                   busy=sum(r["state"] == "busy" for r in rows),
                   bg_offered=sum(r["background_offered"] for r in group),
                   bg_delivered=sum(r["background_delivered"] for r in group),
                   read_p50_us=pct([r["read_ns"] for r in good], 500) / 1000,
                   record_p50_us=pct([r["record_ns"] for r in good], 500) / 1000,
                   ack_p50_us=pct([r["ack_ns"] for r in good], 500) / 1000,
                   **{name + "_us": pct(latency, p) / 1000 for name, p in
                      (("p50", 500), ("p95", 950), ("p99", 990), ("p999", 999), ("max", 1000))},
                   median_run_p99_us=median(r["p99_ns"] for r in group) / 1000,
                   worst_run_p99_us=max(r["p99_ns"] for r in group) / 1000)


def main():
    for case in json.loads((here / "copy.json").read_text())["cases"]:
        for method in ("prepared_batch", "binary_copy"):
            for stage in ("committed", "verified"):
                sample = case[method][stage]
                for key, q in (("p50", 500), ("p95", 950), ("p99", 990), ("p999", 999), ("max", 1000)):
                    if sample[key + "_ns"] != pct(sample["raw_ns"], q):
                        raise ValueError("inconsistent COPY data")
    rows = [r for path in sorted(here.glob("*.jsonl.gz")) for r in measurements(path)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
