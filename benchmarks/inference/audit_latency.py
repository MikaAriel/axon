"""Review two opposite-order latency reports. No profile publication or dispatch."""
import argparse
import json
import math
from pathlib import Path
import sys

from latency import Plan, check_counts, check_path, compare
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "python"))
import axon_adaptive as policy
from axon_execution import require, valid_hash


def inspect(report):
    require(report["schema"] == "axon.inference.latency.v1" and not report["sample_vram"]
            and report["deadline_guarantee"] is False and report["samples"] >= 1000
            and report["harness_sha256"] == compare.digest(ROOT / "latency.py")
            and report["fixture_sha256"] == compare.digest(compare.SCRIPT), "unexpected protocol")
    require(len(set(report["input_sha256"])) == 2 and all(valid_hash(x) for x in
            [report["payload_sha256"], report["binary_sha256"], *report["input_sha256"]]), "identity")
    observed = {}
    for name, row in report["rows"].items():
        require(row["status"] == "ok", "failed case: " + name)
        m, p = row["measurement"], Plan(**row["plan"])
        check_counts(m, p, report["samples"])
        check_path(p, m["diagnostics"], report["payload_sha256"])
        require(m["rss_kib"] > 0 and m["elapsed_ns"] > 0 and m["prepare_ns"] > 0 and
                m["worker_late"] <= m["deadline_misses"] and math.isfinite(m["checksum"]) and
                0 <= row["max_abs_error"] <= 2e-5, "invalid measurement")
        if p.mixed:
            require(math.isfinite(m["background_checksum"]) and
                    0 <= row["bulk_max_abs_error"] <= 2e-5, "invalid background")
        for rate, count in [("background", "background_completed"), ("completed", "completed"),
                            ("offered", "offered")]:
            require(math.isclose(m[rate+"_per_s"], 1e9*m[count]/m["elapsed_ns"]), "invalid throughput")
        base = row["baseline"]
        if base:
            parent = report["rows"][base]["plan"]
            require(sum(parent[k] != v for k, v in row["plan"].items()) == 1, "confounded comparison")
        diag = m["diagnostics"]
        context = diag["backend"].get("context", {})
        gpu = context.get("cuda", {})
        observed[name] = [row["plan"], base, m["allowed_cpus"], m["reserved_bytes"],
                          m["checksum"], m["background_checksum"], diag["contract"],
                          [gpu.get(k) for k in ("device_key", "driver_api", "build_api", "latency_sms",
                                                "bulk_sms", "latency_polls", "bulk_polls")],
                          diag["backend"].get("plan", {}).get("gemm")]
    return observed


def advisory(rows, base, alternative):
    # Only compare the declared single-variable alternatives. Exclude RT
    # dispatch and keep the full load, queue and deadline in both records.
    pair = [rows[k] for k in (base, alternative)]
    a, b = (row["measurement"] for row in pair)
    require(pair[1]["baseline"] == base and a["deadline_ns"] == b["deadline_ns"]
            and a["allowed_cpus"] == b["allowed_cpus"], "unmatched alternative")
    if any(m["completed"] != m["offered"] for m in (a, b)):
        return "incomplete delivery"
    if any(m["deadline_misses"] for m in (a, b)):
        return "deadline misses"
    if a["diagnostics"]["device"] == -1:
        require(b["diagnostics"]["device"] == -1, "device changed")
        labels = ("direct", "prepared")
    else:
        labels = ("staged", "lt")
        hw = [m["diagnostics"]["backend"]["context"]["cuda"] for m in (a, b)]
        require(all(hw[0][k] == hw[1][k] for k in ("device_key", "driver_api", "build_api")), "device changed")
    candidates = []
    for route, m in zip(labels, (a, b)):
        ns = m["delivered_ns"]
        ctx = m["diagnostics"]["backend"].get("context", {})
        candidates.append(policy.Candidate(route, m["prepare_ns"], ns["p50"], ns["p99"], m["completed"],
                                           ordered=True, available=True, correct=True,
                                           pinned_bytes=ctx.get("pinned_peak_bytes", 0),
                                           device_bytes=ctx.get("device_peak_bytes", 0)))
    contract = a["diagnostics"]["contract"]
    limits = dict(calls=a["offered"], pinned_bytes=contract["pinned_limit"],
                  device_bytes=contract["device_limit"], deadline_ns=a["deadline_ns"], mode="tune")
    first, other = candidates
    require(policy.choose(first, [other], realtime=True, **limits) is first, "RT policy changed")
    if policy.choose(first, [other], **limits) is first:
        return "retained by adaptive policy"
    if any(b["delivered_ns"][k] > a["delivered_ns"][k] for k in ("p999", "max")):
        return "tail regression"
    return "offline candidate only"


def review(a, b):
    require(list(a["rows"]) == list(reversed(b["rows"])) and a["rows"], "require opposite orders")
    require({k: v for k, v in a.items() if k != "rows"} == {k: v for k, v in b.items() if k != "rows"}
            and inspect(a) == inspect(b), "changed bindings or outputs")
    if "chain" in a["rows"]:
        pair = ("chain", "lt")
    else:
        pair = ("cpu", "service")
    return [advisory(doc["rows"], *pair) for doc in (a, b)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("forward", "reverse"):
        parser.add_argument("--"+label, type=Path, default=ROOT / "latency-results" / (label+".json"))
    args = parser.parse_args()
    docs = [json.loads(p.read_text()) for p in (args.forward, args.reverse)]
    print(json.dumps(dict(advisory=review(*docs), published=False, hard_rt=False)))
    for doc in docs:
        for name, row in doc["rows"].items():
            m = row["measurement"]
            ns = m["delivered_ns"]
            print(name, *(round(ns[k]/1000, 3) for k in ("p50", "p95", "p99", "p999", "max")),
                  m["deadline_misses"], round(m["background_per_s"]), m["rss_kib"])
