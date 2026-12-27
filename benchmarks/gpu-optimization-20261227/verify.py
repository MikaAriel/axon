"""Rebuild the comparison from timing files. Python standard library, no CUDA."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "tools"))
import extract_trace
import benchmark_gpu_batch as batch
import benchmark_gpu_graph as graph
import benchmark_gpu_host as host
import benchmark_gpu_policy as bench
import benchmark_gpu_prepare as prepare
import benchmark_gpu_reuse as reuse
from benchmark_gpu_policy import policy

DEVICES = ("v100", "gb10", "a4000-0", "blackwell", "a4000-2")
check = policy.check


def read(path):
    return json.loads(path.read_bytes())


def check_tuning(path, trials):
    entries = list(map(json.loads, path.read_text().splitlines()))
    wanted = [c["key"] for c in trials[0]["cases"] if c["key"][0] in ("gemm", "masked_pool")]
    check([e["key"] for e in entries] == wanted)
    for entry in entries:
        info, key = entry["result"], entry["key"]
        check(entry["seed"] == 99491 and policy.positive(info["tune_ns"]))
        gemm = key[0] == "gemm"
        rows = info["candidates"]
        for r in rows:
            if r.get("status", "valid") == "valid":
                times = r["times_ns"]
                check(len(times) == 3 and all(len(t) == 8 and all(map(policy.positive, t)) for t in times))
                check(round(median(median(t) for t in times)) == r["median_ns"])
        candidates = [r for r in rows[2:] if r["status"] == "valid"] if gemm else rows
        if candidates:
            winner = min(candidates, key=lambda r: r["median_ns"])
            check(winner["flags"] == info["flags"])
            if gemm:
                check(info["choice"] == winner["choice"])
        else:
            check(not info["flags"])
        for trial in trials[:2]:
            case = next(c for c in trial["cases"] if c["key"] == key)
            check(case["flags"] == (info["flags"] or policy.FLAGS[key[0]]))
            if gemm and info["flags"] and policy.eligible(case):
                check(policy.lt_signature(info["choice"]) == policy.lt_signature(case["algorithm_info"]))


def device(name):
    root = ROOT / name
    doc = read(root / "confirm.json")
    timings = [root / "screen.gz", root / "confirm.gz"]
    table = bench.export_verified(doc, timings)
    path = root / "execution.json"
    check(table == read(path) and table["scope"] == "local")
    trials = doc["runs"][0]["trials"]
    check([t["seed"] for t in trials] == [1729, 14021, 53813])
    keys = [[op, bits, m, k, n, 1000] for bits in (32, 64) for op, m, k, n in bench.SHAPES]
    check(all([c["key"] for c in t["cases"]] == keys for t in trials[:2]))
    check_tuning(root / "tune.jsonl", trials)
    buf = io.StringIO()
    with redirect_stdout(buf):
        bench.report(doc)
    check(buf.getvalue() == (root / "report.csv").read_text())
    rules = policy.unpack_policy(table, True)
    replay = read(root / "replay.json")
    check(replay["execution"] == table["fingerprint"] and replay["fingerprint"] == doc["fingerprint"]
          and replay["selected"] == len(rules) and replay["seed"] == 721003)
    check(replay["checked"] == [
        dict(key=k, expected_calls=n, reason="gpu_profile" if n == k[-1] and tuple(k) in rules else "resident_inputs")
        for k in keys for n in (k[-1], 999)])
    verdict = bench.verify_audit(path, root / "audit.json", root / "audit.gz")
    audit = read(root / "audit.json")
    calls = sum(c["key"][-1] * len(c["pairs"]) * 2 for t in trials for c in t["cases"])
    print(name, "resident", calls, "audit", verdict, "replays", len(replay["checked"]),
          "bytes", (root / "confirm.json").stat().st_size, path.stat().st_size)
    record = read(root / "graph.json")
    check(record["identity"] == table["identity"] and record["boot"] == table["boots"][0])
    print(name, "graph_ms", {k: round(v/1e6, 4) for k, v in graph.verify(record).items()})
    rec = read(root / "reuse.json")
    check(rec["profile"] == table["fingerprint"] and rec["identity"] == table["identity"])
    for case in rec["cases"]:
        check(tuple(case["key"]) in rules)
    print(name, "reuse", reuse.verify(rec))
    for n in (128, 256):
        data = read(root / f"batch-{n}.json")
        sample = read(root / f"host-{n}.json")
        check(data["identity"] == sample["identity"] == table["identity"])
        check(data["boot"] == sample["boot"] == table["boots"][0] and data["libraries"] == table["libraries"])
        check(data["shape"] == [n]*3 and data["block_count"] == 8 and data["batch"] == 64 and sample["size"] == n)
        fp = data.pop("fingerprint")
        check(fp == batch.digest(data) and batch.summarize(data) == data["summary"])
        print(name, n, "batch_ms", {k: round(v["median_total_ns"]/1e6, 4) for k, v in data["summary"].items()})
        print(name, n, "host_ms", {k: round(v/1e6, 4) for k, v in host.verify(sample).items()})
    if ("transpose", 32, 1024, 1024, 1024, 1000) in rules:
        docs = [read(root / f"prepare-{i}.json") for i in (1, 2, 3)]
        check(all(r["execution"] == table["fingerprint"] and r["source"] == doc["fingerprint"] for r in docs))
        print(name, "prepare_us", {k: round(v/1000, 3) for k, v in prepare.verify(docs).items()})
    return calls, verdict, audit["cases"]


def rows(name, cases):
    for case in cases:
        a, b = zip(*case["pairs"])
        base, test = [median(x["total_ns"] for x in side) for side in (a, b)]
        yield [name, *case["key"], case["kernel"], base / 1e6, test / 1e6, round(test/base, 6),
               *(median(x["p99_ns"] for x in side) for side in (a, b)),
               *(sum(x["over_ms"] for x in side) for side in (a, b)),
               int(policy.eligible(case)), "|".join(policy.reject_reasons(case))]


def prior_decisions():
    selected = total = 0
    for name in DEVICES:
        directory = ROOT.parent / "gpu-policy-20261227" / name
        source = read(directory / "policy.json")
        table = bench.export_verified(source, [directory/"screen.gz", directory/"confirm.gz"])
        old = policy.inspect(source, explicit=True)
        check(old == policy.unpack_policy(table, explicit=True))
        selected += len(old)
        total += len(source["runs"][0]["trials"][0]["cases"])
    check((selected, total) == (38, 110))
    print("previous selection parity", selected, total-selected)


def verify(devices):
    total = Counter()
    lines = io.StringIO()
    writer = csv.writer(lines, lineterminator="\n")
    writer.writerow("device op bits m k n calls kernel baseline_ms candidate_ms ratio base_p99_ns "
                    "test_p99_ns base_over_ms test_over_ms passed rejected_by".split())
    for name in devices:
        calls, verdict, cases = device(name)
        writer.writerows(rows(name, cases))
        total.update(screen_and_confirm=calls, audit=verdict["calls"],
                     selected=verdict["tested"], passed=verdict["passed"])
    print("totals", dict(total))
    return lines.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--write", action="store_true", help="generate audit.csv for a new measurement set")
    args = parser.parse_args()
    if args.device:
        verify([args.device])
    else:
        for variant in ("parallel", "fused128"):
            print(variant, extract_trace.verify(read(ROOT / "gb10" / f"trace-{variant}.json")))
        prior_decisions()
        result = verify(DEVICES)
        if args.write:
            (ROOT / "audit.csv").write_text(result)
        else:
            check(result == (ROOT / "audit.csv").read_text())
            for line in (ROOT / "SHA256SUMS").read_text().splitlines():
                digest, file = line.split("  ", 1)
                check(digest == hashlib.sha256((ROOT / file).read_bytes()).hexdigest())
            print("timings, tables and hashes verified")
