"""Recompute the published, anonymized comparisons without activating any profile."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "python"))
import axon_session_total as total
from axon_execution import require


def verify(filename, cases):
    with (ROOT / filename).open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(cases)*14, "wrong number of fresh processes")
    for case in cases:
        data = [r for r in rows if int(r["case"]) == case]
        require(len(data) == 14, "missing process")
        pairs = []
        for i in range(7):
            phase = "holdout" if i else "proposal"
            pair = dict(phase=phase)
            for j, raw in enumerate(data[2*i:2*i+2]):
                side = ("baseline", "candidate")[(i+j) % 2]
                row = {k: float(v) if k == "max_abs_error" else int(v) for k, v in raw.items()
                       if k not in ("phase", "side", "policy", "selected")}
                require(raw["phase"] == phase and int(raw["order"]) == j+1 and raw["side"] == side
                        and row["seed"] == (9921 if case in (6, 7) else 74193)+i
                        and row["calls"] == (128 if case == 1 else 4096 if case == 7 else 1024)
                        and 0 <= row["max_abs_error"] <= (5e-7 if case >= 10 else 0) and row["rss_kib"] > 0
                        and row["arena_bytes"] <= row["prepare_arena_bytes"]
                        and 0 < row["p50_ns"] <= row["p95_ns"] <= row["p99_ns"]
                        <= row["p999_ns"] <= row["max_ns"] < row["total_ns"]
                        and row["setup_ns"] + row["first_ns"] < row["total_ns"], "invalid trial")
                policy = ("cpu" if case <= 3 else "cpu-fused") if side == "baseline" else (
                    "cpu-tile" if case in (5, 6, 7, 9) else "session")
                require(raw["policy"] == policy and row["samples"] == (
                    (128 if case == 3 else 8) if policy == "session" else 0), "wrong policy")
                if policy == "cpu-tile":
                    require(row["cpu_tile_rows"] == 256 and row["cpu_threads"] == (1 if case == 5 else 2),
                            "wrong tile")
                if case >= 8:
                    counts = (4, 10 if case >= 10 else 0) if policy == "session" else (0, 0)
                    require((row["measured_cpu"], row["measured_cuda"]) == counts, "incomplete survey")
                    allowed = {policy}
                    if policy == "session":
                        allowed = {"cpu-tile256-t2", "cpu-fused"}
                        if case >= 10:
                            allowed.update({"cuda-replay", "cuda-linear-replay", "cuda-linear-replay-poll",
                                            "cuda-packed-linear-replay"})
                    require(raw["selected"] in allowed, "unexpected selection")
                pair[side] = row
            pairs.append(pair)
        summary = total.summarize(pairs)
        print(case, *(round(summary[s]["medians"]["total_ns"]/1e6, 2) for s in ("baseline", "candidate")),
              round(summary["median_total_ratio"], 4), summary["total_wins"], summary["p99_nonworse"])


if __name__ == "__main__":
    verify("total-20261229.csv", range(1, 8))
    verify("total-devices-20261229.csv", range(8, 12))
