"""Recompute the published, anonymized CPU comparisons without activating any profile."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "python"))
import axon_session_total as total
from axon_execution import require


def verify():
    with (ROOT / "total-20261229.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 98, "expected seven fresh-process comparisons")
    for case in range(1, 8):
        data = [r for r in rows if int(r["case"]) == case]
        require(len(data) == 14, "missing process")
        pairs = []
        for i in range(7):
            phase = "holdout" if i else "proposal"
            pair = dict(phase=phase)
            for j, raw in enumerate(data[2*i:2*i+2]):
                side = ("baseline", "candidate")[(i+j) % 2]
                row = {k: int(v) for k, v in raw.items()
                       if k not in ("phase", "side", "policy", "selected")}
                require(raw["phase"] == phase and int(raw["order"]) == j+1 and raw["side"] == side
                        and row["seed"] == (74193 if case <= 5 else 9921)+i
                        and row["calls"] == (128 if case == 1 else 4096 if case == 7 else 1024)
                        and row["max_abs_error"] == 0 and row["rss_kib"] > 0
                        and row["arena_bytes"] <= row["prepare_arena_bytes"]
                        and 0 < row["p50_ns"] <= row["p95_ns"] <= row["p99_ns"]
                        <= row["p999_ns"] <= row["max_ns"] < row["total_ns"]
                        and row["setup_ns"] + row["first_ns"] < row["total_ns"], "invalid trial")
                policy = ("cpu" if case <= 3 else "cpu-fused") if side == "baseline" else (
                    "session" if case <= 4 else "cpu-tile")
                require(raw["policy"] == policy and row["samples"] == (
                    (128 if case == 3 else 8) if policy == "session" else 0), "wrong policy")
                if policy == "cpu-tile":
                    require(row["cpu_tile_rows"] == 256 and row["cpu_threads"] == (1 if case == 5 else 2),
                            "wrong tile")
                pair[side] = row
            pairs.append(pair)
        summary = total.summarize(pairs)
        print(case, *(round(summary[s]["medians"]["total_ns"]/1e6, 2) for s in ("baseline", "candidate")),
              round(summary["median_total_ratio"], 4), summary["total_wins"], summary["p99_nonworse"])


if __name__ == "__main__":
    verify()
