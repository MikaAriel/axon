"""Check AB/BA pairs and recompute pooled percentiles in microseconds."""
from collections import defaultdict
import csv
import gzip
from pathlib import Path
from statistics import median
import sys


def read(path):
    rows = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as source:
        for row in csv.DictReader(source):
            key = row["rows"], row["columns"], row["trace"]
            pair = int(row["pair"])
            if len(rows[key]) != pair or row["order"] != ("AB" if pair % 2 == 0 else "BA"):
                raise ValueError(f"unexpected pair or order in {path}")
            times = int(row["old_ns"]), int(row["new_ns"])
            if min(times) <= 0:
                raise ValueError(f"invalid time in {path}")
            rows[key].append(times)
    pg = any(k[2].startswith("read-") for k in rows)
    shapes = [(64, 4), (1024, 4), (1024, 16)] if pg else [(64, 8), (1024, 4), (1024, 32), (4096, 4)]
    traces = (["decode-int8", "decode-mixed", "read-int8", "read-mixed"] if pg
              else ["hit", "slide", "one", "scattered", "epoch"])
    expected = {(str(n), str(c), t) for n, c in shapes for t in traces}
    if rows.keys() != expected or any(len(v) != (256 if pg else 512) for v in rows.values()):
        raise ValueError(f"incomplete trace in {path}")
    return rows


def summary(paths):
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("supply separate process runs")
    runs = [read(p) for p in paths]
    if any(run.keys() != runs[0].keys() for run in runs):
        raise ValueError("mismatched measurement types")
    print("rows,cols,trace,n,old_p50,new_p50,old_p99,new_p99,old_max,new_max,median_paired_reduction_pct,wins")
    for key in runs[0]:
        pairs = [pair for run in runs for pair in run[key]]
        n = len(pairs)
        vectors = [sorted(v) for v in zip(*pairs)]
        p50 = [median(v) / 1000 for v in vectors]
        p99 = [v[(99 * n - 1) // 100] / 1000 for v in vectors]
        maximum = [v[-1] / 1000 for v in vectors]
        reduction = round(100 * median(1 - b / a for a, b in pairs), 1)
        wins = sum(b < a for a, b in pairs)
        print(*key, n, *p50, *p99, *maximum, reduction, wins, sep=",")


if __name__ == "__main__":
    summary([Path(name) for name in sys.argv[1:]])
