"""Validate all alternating 64 KiB trials and summarize paired observations."""
import csv
from statistics import median
import sys


def main(path):
    paths = ("grpc_uds", "shm_staged", "shm_sealed", "grpc_tls_loopback")
    pairs = range(1, 11)
    values = {}
    with open(path, newline="", encoding="ascii") as handle:
        rows = csv.DictReader(handle)
        for pair in pairs:
            order = ("base", "session") if pair % 2 else ("session", "base")
            for position, revision in enumerate(order, 1):
                for transport in paths:
                    times, cpus = [], set()
                    for call in range(1, 101):
                        row = next(rows, None)
                        expected = (pair, position, revision, transport, 65536, call)
                        if row is None or (
                            int(row["pair"]), int(row["position"]), row["revision"],
                            row["path"], int(row["bytes"]), int(row["call"])
                        ) != expected:
                            raise ValueError(f"missing or out-of-order sample {expected}")
                        times.append(int(row["elapsed_ns"]))
                        cpus.add(float(row["sender_cpu_us_per_frame"]))
                    if min(times) <= 0 or len(cpus) != 1 or not (0 < min(cpus) < float("inf")):
                        raise ValueError(f"invalid timing for {pair}, {revision}, {transport}")
                    times.sort()
                    values[pair, revision, transport] = (times[49] / 1000, times[98] / 1000, cpus.pop())
        if next(rows, None) is not None:
            raise ValueError("unexpected trailing samples")

    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(("path", "metric", "pairs", "base_median_us", "session_median_us",
                     "median_paired_reduction_pct", "session_faster_pairs"))
    for transport in paths:
        for index, metric in enumerate(("p50", "p99", "sender_cpu_per_frame")):
            before, after = ([values[pair, revision, transport][index] for pair in pairs]
                             for revision in ("base", "session"))
            delta = [100 * (1 - b / a) for a, b in zip(before, after)]
            output.writerow((transport, metric, len(delta), f"{median(before):.4f}",
                             f"{median(after):.4f}", f"{median(delta):.2f}",
                             sum(value > 0 for value in delta)))


if __name__ == "__main__":
    main(sys.argv[1])
