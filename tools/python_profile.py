#!/usr/bin/env python3
"""Package, check and review AXON Python measurements without executing their contents."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

from benchmark_features import validate_python_file
from benchmark_python import fingerprint
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from _axon_policy import PROVIDERS, SCHEMA as POLICY, check_policy, require
sys.path.pop(0)

SCHEMA = "axon.python-profile.v1"
MATRICES = ("python-f32", "python-f64")
OPTIONAL = ("python-workloads", "python-fft", "python-device")
ROOT = Path(__file__).resolve().parents[1]
STAMP = "%Y%m%dT%H%M%SZ"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(doc, output, sort_keys=True, separators=(",", ":"), allow_nan=False)
        output.write("\n")
    print(path)


def check(doc):
    require(doc["schema"] == SCHEMA and doc["status"] == "complete" and
            doc["fingerprint"] == fingerprint(doc), "invalid Python profile or fingerprint")
    require(re.fullmatch("[a-z0-9][a-z0-9-]{0,79}", doc["target"]), "invalid target")
    stamp = datetime.strptime(doc["created_utc"], STAMP)
    require(stamp.strftime(STAMP) == doc["created_utc"], "invalid UTC timestamp")
    require(doc["boot_token"] is None or re.fullmatch("[a-f0-9]{64}", doc["boot_token"]),
            "invalid boot token")
    measurements = doc["measurements"]
    require(set(measurements).intersection(MATRICES) and set(measurements) <= set(MATRICES + OPTIONAL),
            "expected at least one matrix benchmark and known instruments")
    for key, report in measurements.items():
        require(report["boot_token"] == doc["boot_token"] and report["conditions"] == doc["conditions"]
                and report["quick"] is doc["quick"] and type(report["quick"]) is bool,
                f"measurement conditions differ for {key}")
        validate_python_file(key + ".json", report)
    return True


def collect(source, target):
    """Accept a complete feature run or a standalone FP32/FP64 sweep for a custom layout."""
    if source.is_dir():
        manifest = load(source / "manifest.json")
        require(manifest["complete"] is True, "incomplete feature run")
        reports = {}
        for row in manifest["runs"]:
            if row["suite"] != "python":
                continue
            name = row["name"]
            key = Path(name).stem
            require(key in MATRICES + OPTIONAL and name == key + ".json" and key not in reports and
                    row["status"] == "measured", "invalid or duplicate instrument")
            raw = (source / name).read_bytes()
            report = json.loads(raw)
            require(hashlib.sha256(raw).hexdigest() == row["sha256"] and
                    row["binary_sha256"] == report["conditions"]["extension_sha256"] and
                    row["tool_sha256"] == report["benchmark_sha256"],
                    f"manifest mismatch for {name}")
            reports[key] = report
        require(set(MATRICES + OPTIONAL[:2]) <= set(reports), "missing Python instruments")
    else:
        report = load(source)
        reports = {f"python-f{report['precision']}": report}
    first = next(iter(reports.values()))
    doc = dict(schema=SCHEMA, target=target, status="complete",
               created_utc=datetime.now(timezone.utc).strftime(STAMP), quick=first["quick"],
               conditions=first["conditions"], boot_token=first["boot_token"], measurements=reports)
    doc["fingerprint"] = fingerprint(doc)
    check(doc)
    return doc


def _identity(report):
    return (report["layout"], report["requested_provider"], report["provider"], report["kernel"],
            report["benchmark_sha256"], report["break_even"]["counts"], report["active_blas"],
            report["break_even"]["rounds"], report.get("provider_identity"),
            report["batch"], report["seed"], report["rounds"], report["iterations"], report["samples"],
            report.get("counters_requested", True))


def _rule(reports):
    first = reports[0]
    provider, kernel = first["provider"], first["kernel"]
    require(provider in PROVIDERS and first["requested_provider"] == provider,
            "review needs an explicit, stable provider")
    identity = first.get("provider_identity")
    require(provider == "axon" or identity, "missing provider binary identity")
    for report in reports:
        sweep = report["break_even"]
        require(_identity(report) == _identity(first), "provider, layout or protocol changed")
        require(sweep["rounds"] >= 5 and sweep["direct_method"] == "bound" and
                report["rounds"] >= 5 and report["samples"] >= 100, "insufficient paired trials")
        require(report["active_blas"] and all(b["num_threads"] == 1 for b in report["active_blas"]),
                "unverified active BLAS")
        for row in sweep["trials"]:
            require(all(row[p + "_provider"] == provider and row[p + "_kernel"] == kernel
                        and row.get(p + "_identity") == identity for p in ("cold", "warm")) and
                    all(row[p + "_provider"] == "axon" for p in ("direct", "warm_direct")) and
                    row["direct_blas"] == report["conditions"]["blas"] and
                    row["prepared_blas"] == report["active_blas"], "unstable provider or BLAS conditions")
    # The benchmark validator recomputes each crossing from paired totals, including
    # setup and teardown. Every boot must pass at that count and all larger counts.
    def cutoff(key):
        values = [r["break_even"][key] for r in reports]
        return None if None in values else max(values)
    return dict(layout=first["layout"], provider=provider, kernel=kernel, provider_identity=identity,
                counts=first["break_even"]["counts"], cold_calls=cutoff("cold_calls"),
                warm_calls=cutoff("warm_calls"))


def _hints(docs):
    samples = [d["measurements"].get("python-workloads") for d in docs]
    if not all(samples):
        return {}
    first = samples[0]
    if any(sample[field] != first[field] for sample in samples
           for field in ("benchmark_sha256", "rounds", "iterations", "seed", "precision")):
        return {}
    hints = {}
    for key, choices in (("threading", [f"thread_{n}" for n in first["threading"]["workers"]]),
                         ("shared", ["shared_loop", "shared_prepared", "shared_graph"]),
                         ("independent", ["independent_loop", "independent_prepared", "independent_graph"]),
                         ("product", ["direct_new", "direct_reuse", "direct_lease", "prepared_view"])):
        if any(sample["rounds"] < 5 or sample[key] != first[key] for sample in samples):
            continue
        def rate(name):
            return median(sample["results"][name]["throughput_calls_s"] for sample in samples)
        winner = max(choices, key=rate)
        if all(s["results"][winner]["throughput_calls_s"] >=
               s["results"][choices[0]]["throughput_calls_s"] * 1.05 for s in samples):
            hints[key] = dict(case=first[key], path=winner)
    return hints


def review(docs, local=False):
    require(len(docs) == 1 if local else len(docs) >= 3, "need one local run or three independent boots")
    first = docs[0]
    evidence = []
    for doc in docs:
        check(doc)
        require(not doc["quick"] and doc["boot_token"], "smoke or unbound boot cannot qualify")
        require(doc["target"] == first["target"] and doc["conditions"] == first["conditions"] and
                set(doc["measurements"]) == set(first["measurements"]), "incompatible profiles")
        evidence.append(dict(boot_token=doc["boot_token"], fingerprint=doc["fingerprint"]))
    rules = [_rule([d["measurements"][key] for d in docs]) for key in MATRICES if key in first["measurements"]]
    result = dict(schema=POLICY, target=first["target"], scope="local" if local else "reviewed",
                  conditions=first["conditions"], evidence=evidence, rules=rules, hints=_hints(docs))
    result["fingerprint"] = fingerprint(result)
    check_policy(result, allow_local=local)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("source", type=Path)
    pack.add_argument("--target", required=True)
    pack.add_argument("--root", type=Path, default=ROOT / "benchmarks/python")
    commands.add_parser("check").add_argument("file", type=Path)
    for action in ("review", "verify"):
        cmd = commands.add_parser(action)
        cmd.add_argument("files", type=Path, nargs="+")
        cmd.add_argument("--local", action="store_true", help="restrict an explicit policy to this boot")
        cmd.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "pack":
            doc = collect(args.source, args.target)
            write(args.root / doc["target"] / (doc["created_utc"] + ".json"), doc)
        elif args.action == "check":
            doc = load(args.file)
            check(doc)
            print(doc["target"], doc["fingerprint"], *sorted(doc["measurements"]))
        else:
            policy = review([load(p) for p in args.files], args.local)
            if args.action == "review":
                write(args.policy, policy)
            else:
                require(load(args.policy) == policy, "policy does not match source measurements")
                print("verified", policy["fingerprint"])
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
