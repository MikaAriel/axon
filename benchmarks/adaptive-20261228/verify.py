#!/usr/bin/env python3
"""Recompute sanitized tables without a GPU or importing an AXON extension."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOOLS = ROOT/"tools"
sys.path.insert(0, str(TOOLS))
import analyze_adaptive as app
from axon_execution import require, digest
from adaptive_device import link_profile
from verify_adaptive_links import DEVICES, unique


def python_table():
    results = []
    for directory in ("wheel", "wheel-sampled"):
        rows = []
        for i in range(1, 7):
            r = json.loads((HERE/directory/f"run-{i}.json").read_text(), object_pairs_hook=unique)
            require(r["session"] == i and r["correct"] is True and r["dropped"] == 0 and
                    r["seen"] == 512 and r["selected"] is None and r["actual"] == r["baseline"] and
                    len(r["order"]) == 512 and all(sorted(o) == list("abo") for o in r["order"]),
                    "wheel session")
            require([e["sequence"] for e in r["events"]] == list(range(1, 513, 31))
                    and all(e["failed"] is False and e["rows"] == 512 and e["inner"] == 16 and
                            e["columns"] == 1 and e["end_ns"] >= e["begin_ns"] for e in r["events"]),
                    "wheel event trace")
            train, validation = r["train"]
            require(train["key"] == validation["key"] and train["run_id"] != validation["run_id"],
                    "wheel training and validation")
            pairs = []
            for trial in r["train"]:
                pair = [app.policy.Candidate(**trial[k]) for k in ("baseline", "alternative")]
                for c in pair:
                    raw = trial["raw_ns"][c.route]
                    require(len(raw) == c.n == 128 and c.p50_ns == app.rank(raw) and
                            c.p99_ns == app.rank(raw, 99), "wheel trial quantiles")
                setup = {c.route:c.setup_ns for c in pair}
                require(digest([trial["key"], setup, trial["raw_ns"]]) == trial["run_id"],
                        "wheel run id")
                pairs.append(pair)
            require(any(app.policy.choose(b, [a], calls=512, mode="tune", device_bytes=0,
                                          pinned_bytes=0) is b for b, a in pairs),
                    "unexpected wheel promotion")
            require(all(len(t) == 512 and all(type(x) is int and x > 0 for x in t)
                        for t in r["ns"].values()), "invalid wheel samples")
            rows.append(r)
        require(len({r["extension"] for r in rows}) == 1, "wheel build drift")
        for arm in ("baseline", "observe", "apply"):
            times = sum((r["ns"][arm] for r in rows), [])
            item = dict(build=directory, arm=arm, n=len(times), p50=app.rank(times),
                        p99=app.rank(times, 99), maximum=max(times),
                        setup=statistics.median(r["setup"][arm] for r in rows))
            for percentile in (50, 99):
                ratios = [app.rank(r["ns"][arm], percentile)/app.rank(r["ns"]["baseline"], percentile)
                          for r in rows]
                for suffix, fn in (("lo", min), ("ratio", statistics.median), ("hi", max)):
                    item[f"p{percentile}_{suffix}"] = f"{fn(ratios):.6f}"
            results.append(item)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
    return out.getvalue().encode("ascii")


def run(name, *options):
    return subprocess.check_output([sys.executable, "-B", str(TOOLS/name), str(HERE), *options])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", type=Path, help="Optional axon_adaptive_replay binary")
    args = parser.parse_args()
    files = {str(p.relative_to(HERE)):p for p in HERE.glob("*/*") if p.is_file()
             and p.suffix in (".json", ".jsonl")}
    entries = {}
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ")
        require(name in files and name not in entries and not files[name].is_symlink(), "unknown input")
        entries[name] = sha
        require(hashlib.sha256(files[name].read_bytes()).hexdigest() == sha, "bad hash "+name)
    require(files.keys() == entries.keys() and len(entries) == 72, "capture set")
    for tag in DEVICES:
        report = link_profile(HERE/"device"/f"device-{tag}.json",
                              [HERE/"pcie"/f"pcie-{tag}-{i}.jsonl" for i in range(1, 4)])
        require(len(report["observations"]) == (45 if tag == "gb10" else 51), "link report")
    tables = {"activity.csv":run("verify_adaptive_links.py", "--activity"),
              "links.csv":run("verify_adaptive_links.py"),
              "decisions.json":run("analyze_adaptive.py", "--decisions"),
              "warm.csv":run("analyze_adaptive.py"),
              "fresh.csv":run("analyze_adaptive.py", "--table", "fresh"),
              "wheel.csv":python_table()}
    for name, data in tables.items():
        require((HERE/name).read_bytes() == data, "table drift "+name)
    require(hashlib.sha256(subprocess.check_output([sys.executable, "-B", str(HERE/"export_csv.py")])).hexdigest() ==
            "1e2e809d09d4a833969613b97f2fb180f04594269a981727a87e2d2936cf95d8",
            "raw CSV drift")
    if args.selector:
        subprocess.run([args.selector.resolve()], input=run("analyze_adaptive.py", "--table", "replay"),
                       check=True)
    print(f"Verified {len(entries)} captures, {len(tables)} regenerated outputs")


if __name__ == "__main__":
    main()
