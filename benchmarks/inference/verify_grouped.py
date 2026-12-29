"""Check the published CPU rows, ordering, memory accounting and fixture identities."""
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from cpu_grouped import fixture


def require(ok):
    if not ok:
        raise ValueError("inconsistent grouped CPU benchmark")


def main():
    groups = {}
    with Path(__file__).with_name("grouped-cpu.csv").open() as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) for k in ("groups", "tokens", "width"))
            groups.setdefault(key, []).append(row)
    require(len(groups) == 12)
    for (count, tokens, width), rows in groups.items():
        with TemporaryDirectory() as folder:
            ref, model, data = fixture(Path(folder), count, tokens, width)
        require([r["variant"] for r in rows] == ["default", "fused", "fused", "default"])
        for i, row in enumerate(rows):
            require(row["payload_sha256"] == model and row["input_sha256"] == data)
            require(int(row["round"]) == i // 2 + 1 and int(row["order"]) == i % 2 + 1)
            require(int(row["repeats"]) == 1000 and int(row["warmup"]) == 50)
            times = [int(row[key]) for key in ("p50_ns", "p95_ns", "p99_ns", "p999_ns", "max_ns")]
            require(times == sorted(times) and times[0] > 0)
            require(all(int(row[k]) > 0 for k in ("first_ns", "prepare_ns", "peak_rss_kib", "arena_bytes")))
            direct = int(row["direct_grouped"])
            require(direct == int(row["variant"] == "fused" and width % 8 == 0))
            require(int(rows[0]["arena_bytes"]) - int(row["arena_bytes"]) == direct * tokens * width * 4)
            error = float(row["max_abs_error"])
            require(0 <= error < 1e-5 and math.isfinite(float(row["checksum"])))
            require(abs(float(row["checksum"]) - ref.sum(dtype="float64")) <= ref.size * error + 1e-8)
    print("Verified 12 synthetic grouped CPU fixtures and 48 measurement rows")


if __name__ == "__main__":
    main()
