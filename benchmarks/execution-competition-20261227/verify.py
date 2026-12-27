"""Offline regeneration of the balanced FP32 host-exchange comparison."""
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
import benchmark_gpu_competition as bench
import benchmark_expression_selection as automatic

DEVICES = ("v100", "gb10", "a4000-0", "blackwell", "a4000-2")


def tables(root, previous=False):
    manifest = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  raw/{p.name}\n"
                       for p in sorted((root / "raw").glob("*.json.gz")))
    check = bench.policy.check
    if not previous:
        for p in sorted((root/"selection").glob("*.json.gz")) + [root/"prior/restore.patch"]:
            manifest += f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n"
    check(len(manifest.splitlines()) == (10 if previous else 31))
    check(manifest == (root/"SHA256SUMS").read_text())
    decisions = []
    devices = set()
    helper = set()
    rows, pairs = [], []
    for name in DEVICES:
        identity = None
        for n in (128, 256):
            with gzip.open(root / "raw" / f"{name}-{n}.json.gz", "rt") as f:
                doc = json.load(f)
            results = bench.verify(doc, current=False)
            check(doc["n"] == n and doc["calls"] == 1000 and len(doc["blocks"]) == 6)
            check(bool(doc["torch"]) == (name == "v100"))
            key = [doc[f] for f in ("boot", "identity", "host", "libraries", "extension", "torch")]
            check(identity is None or key == identity)
            identity = key
            devices.add(doc["identity"]["device_key"])
            helper.add(doc["helper"])
            if not previous:
                for budget in (0, 500000):
                    with gzip.open(root/"selection"/f"{name}-{n}-{budget}.json.gz", "rt") as f:
                        trial = json.load(f)
                    check(all(trial[k] == doc[k] for k in ("helper", "identity", "boot", "host")))
                    check(trial["budget"] == budget and trial["n"] == n)
                    decisions.extend(dict(board=name, **r) for r in automatic.verify(trial))
            for method, row in results.items():
                rows.append(dict(board=name, n=n, path=method, expression_mode=doc["expression_mode"],
                                 **{k: v for k, v in row.items() if k != "block_ns"}))
            for candidate in ("chained", "replay", "expression"):
                for base in results:
                    if base in ("expression", "replay", candidate):
                        continue
                    times = list(zip(results[candidate]["block_ns"], results[base]["block_ns"]))
                    fraction = median(a/b for a, b in times)
                    wins = sum(a < b for a, b in times)
                    try:
                        bench.gate(results, candidate, base)
                        passed = True
                    except ValueError:
                        passed = False
                    pairs.append(dict(board=name, n=n, path=candidate, baseline=base, wins=wins,
                                      pairs=len(times), paired_ratio=fraction, passed=passed))
    check(len(devices) == 5 and len(helper) == 1 and sum(r["verified"] for r in rows) == 324000)
    if previous:
        return {"prior/summary.csv": rows, "prior/pairs.csv": pairs}
    check(len(decisions) == 60 and sum(r["checked"] for r in decisions) == 60000)
    return {"summary.csv": rows, "pairs.csv": pairs, "selection.csv": decisions}


if __name__ == "__main__":
    reports = {**tables(ROOT), **tables(ROOT/"prior", True)}
    for name, data in reports.items():
        output = io.StringIO()
        writer = csv.DictWriter(output, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        if sys.argv[1:] == ["--csv", name]:
            sys.stdout.write(output.getvalue())
        elif not sys.argv[1:]:
            bench.policy.check(output.getvalue() == (ROOT / name).read_text())
            print(f"{name}  {len(data)} rows verified")
    if sys.argv[1:] and sys.argv[1:] not in (["--csv", k] for k in reports):
        raise SystemExit("usage: verify.py [--csv NAME]")
