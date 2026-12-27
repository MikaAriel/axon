#!/usr/bin/env python3
"""Validate the five-system Python measurements and rebuild the tables without a GPU."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from axon_execution import MODES, select
from benchmark_python import fingerprint
from benchmark_python_device import validate_device
from benchmark_python_total import validate_total
import execution_profile
import python_profile


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_replay(receipt, policy):
    check(receipt["schema"] == "axon.python-replay.v1" and receipt["scope"] == "local"
          and receipt["fingerprint"] == fingerprint(receipt)
          and receipt["target"] == policy["target"] and receipt["sources"] == policy["evidence"]
          and receipt["policy_sha256"] == policy["fingerprint"], "unmatched Python replay")
    for rule, run in zip(policy["rules"], receipt["rules"], strict=True):
        check(run["precision"] == rule["layout"]["precision"] and run["range_checked"] is True
              and run["explicit_checked"] is True, "missing range or override test")
        for phase, case in zip(("cold", "warm"), run["cases"], strict=True):
            count, cutoff = rule["counts"][-1], rule[phase + "_calls"]
            prepared = cutoff is not None and count >= cutoff
            check(case["reason"] == "profile_" + phase and case["expected_calls"] == count
                  and case["method"] == ("prepared" if prepared else "direct")
                  and case["provider"] == (rule["provider"] if prepared else "axon")
                  and case["kernel"] and (not prepared or case["kernel"] == rule["kernel"])
                  and case["verified_outputs"] == 3, "wrong Python selection or result count")


def check_activation(receipt, policy):
    key, run = policy["key"], policy["runs"][0]
    check(receipt["target"] == policy["target"] and receipt["policy"] == policy["fingerprint"]
          and (key["bits"], key["m"], key["k"], key["n"], key["depth"], key["calls"])
          == (32, 1024, 1024, 1, 2, 1000), "unmatched graph replay")
    for mode, result in zip(("shadow", "apply", "off"), receipt["results"], strict=True):
        decision = select(key, policy, mode=mode, boot_token=run["boot_token"])
        actual = decision["proposal"] if decision["applied"] else "python"
        counts = {"python": [0, 0, 0], "staged": [1000, 0, 0],
                  "chained": [0, 1000, 0], "replay": [0, 1, 999]}
        check(result["decision"] == decision and result["mode"] == mode and result["actual"] == actual
              and result["counts"] == counts[actual] and result["verified"] == 1000
              and result["d2h_bytes"] == result["h2d_bytes"] == 4096000, "invalid graph activation")


def collect(index, load):
    tables, counts = defaultdict(list), Counter()
    boots, devices, targets = set(), set(), set()
    for host, records in index.items():
        gpu, conditions = {}, []
        for item in records["python"]:
            doc, replay = load(item["profile"]), load(item["replay"])
            policy = python_profile.review([doc], local=True)
            check_replay(replay, policy)
            target, reports = doc["target"], doc["measurements"]
            check(item["profile"] == f"python/{target}/{doc['created_utc']}.json", "wrong Python source")
            check(target not in targets, "duplicate Python profile")
            targets.add(target)
            counts["profiles"] += 1
            conditions.append(doc["conditions"])
            if len(conditions) == 1:
                boot = doc["boot_token"]
                check(boot not in boots, "duplicate system boot")
                boots.add(boot)
            check(boot == doc["boot_token"], "mixed boots")
            for rule in policy["rules"]:
                bits = rule["layout"]["precision"]
                record = reports[f"python-f{bits}"]
                check(record["counters_requested"] is False, "unexpected PMU request")
                results = record["results"]
                row = dict(host=host, target=target, bits=bits, rows=record["rows"],
                           k=record["k"], cols=record["cols"], batch=record["batch"],
                           provider=rule["provider"], kernel=rule["kernel"],
                           cold_calls=rule["cold_calls"], warm_calls=rule["warm_calls"])
                for name in ("numpy", "direct", "prepared", "numpy_flat", "prepared_stack", "runtime_auto"):
                    row[name + "_ns"] = results[name]["median_ns_per_product"] if name in results else None
                tables["cpu"].append(row)
                counts["outputs"] += 6
            if "python-fft" in reports:
                counts["suites"] += 1
                for r in reports["python-fft"]["results"]:
                    tables["fft"].append(dict(host=host, target=target, bits=r["precision"], op=r["op"],
                        n=r["n"], numpy_ns=r["median_ns"]["numpy"], prepared_ns=r["median_ns"]["prepared"],
                        prepare_ns=r["prepare_ns"], max_error=r["max_abs_error"]))
                for name, result in reports["python-workloads"]["results"].items():
                    tables["workloads"].append(dict(host=host, target=target, path=name,
                                                    calls_s=result["throughput_calls_s"]))
            if "python-device" in reports:
                fp32, fp64 = reports["python-device"], load(item["fp64"])
                validate_device(fp64)
                check(all(fp32[k] == fp64[k] for k in ("gpu", "boot_token", "conditions", "shape",
                      "runtime_c_sha256", "benchmark_sha256", "quick")), "unmatched GPU reports")
                gpu[target] = fp32["gpu"]["name"]
                for bits, data in ((32, fp32), (64, fp64)):
                    check(data["shape"] == [256] * 3 and data["precision"] == bits, "wrong CUDA layout")
                    for name, result in data["results"].items():
                        check(result["calls"] == 250, "unexpected CUDA sample count")
                        times = result["latency_ns"]
                        tables["device"].append(dict(host=host, target=target, gpu=gpu[target], bits=bits,
                            path=name, device=result["device"], p50_ns=times["p50"], p99_ns=times["p99"],
                            setup_to_first_host_ns=result["setup_to_first_host_ns"]))
        for bits, path in zip((32, 64), records["totals"], strict=True):
            doc = load(path)
            counts["trials"] += validate_total(doc)
            opts = doc["options"]
            check(doc["boot_token"] == boot and doc["conditions"] in conditions
                  and opts["precision"] == bits and opts["rows"] == opts["k"] == opts["cols"] == 128
                  and not opts["quick"] and opts["counts"] == [1, 10, 100, 1000]
                  and all(r["profile_status"] == "no_profile" for r in doc["trials"]
                          if r["path"] == "auto"), "unmatched totals")
            for summary in doc["summary"]:
                row = dict(host=host, bits=bits, rounds=opts["rounds"], calls=summary["calls"],
                           path=summary["path"], lifecycle_ns=summary["lifecycle_ns"])
                for phase in ("first", "reused"):
                    row[phase + "_ns"] = summary[phase]["total_ns"]
                    row[phase + "_setup_ns"] = summary[phase]["setup_ns"]
                tables["totals"].append(row)
        for item in records["execution"]:
            doc = load(item["profile"])
            policy = execution_profile.review([doc], local=True)
            check_activation(load(item["replay"]), policy)
            target, run, key = policy["target"], policy["runs"][0], policy["key"]
            check(item["profile"] == f"execution/{target}/{doc['created_utc']}.json", "wrong graph source")
            check(gpu.pop(target) == key["gpu"] and key["gpu_token"] not in devices
                  and run["boot_token"] == boot, "unmatched GPU or duplicate device")
            devices.add(key["gpu_token"])
            for mode in MODES:
                rows = run["scores"][mode]
                tables["graphs"].append(dict(host=host, target=target, gpu=key["gpu"], mode=mode,
                    median_total_ns=median(r["total_ns"] for r in rows),
                    median_p99_ns=median(r["p99_ns"] for r in rows), misses=sum(r["misses"] for r in rows),
                    decision=run["reasons"].get(mode, "baseline"), applied=policy["winner"] or "python"))
                counts["timed_graph_calls"] += len(rows) * key["calls"]
            counts["activation_calls"] += 3 * key["calls"]
        check(not gpu, "missing execution measurement")
        for path in records["periodic"]:
            p = load(path)
            check(host == "rt" and p["rt_kernel"] and p["period_ns"] == 1000000
                  and p["iterations"] == p["verified"] == p["on_time_verified"] == 10000
                  and p["deadline_misses"] == p["cpp_allocations"] == 0, "RT control mismatch")
            counts["rt_controls"] += 1
    counts.update(systems=len(boots), gpus=len(devices), fft_cases=len(tables["fft"]))
    return tables, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate CSV files from the recorded inputs")
    args = parser.parse_args()
    sources = {HERE / "index.json", HERE / "device-tests.json", Path(__file__).resolve()}

    def load(name):
        path = (HERE.parent / name).resolve()
        check(path.is_relative_to(HERE.parent) and path.suffix == ".json" and path not in sources,
              f"invalid or duplicate source: {name}")
        sources.add(path)
        return read(path)

    tables, counts = collect(read(HERE / "index.json"), load)
    tests = read(HERE / "device-tests.json")
    check(tests["AXON_TEST_CUDA"] == "1" and tests["script"] == "tests/python_device_test.py"
          and set(tests["results"]) == {r["target"] for r in tables["device"]}
          and all(re.fullmatch(r"\.{14}\n-+\nRan 14 tests in [0-9.]+s\n\nOK", text)
                  for text in tests["results"].values()), "incomplete CUDA Python tests")
    check(counts == dict(systems=5, gpus=6, profiles=29, outputs=216, suites=7, fft_cases=280,
                         trials=1056, timed_graph_calls=144000, activation_calls=18000, rt_controls=2),
          f"incomplete collection: {counts}")
    for name, rows in tables.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = HERE / (name + ".csv")
        data = buf.getvalue().encode()
        if args.write:
            path.write_bytes(data)
        check(path.read_bytes() == data, f"table differs: {name}")
        sources.add(path)
    manifest = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
                       for p in sorted(sources))
    if args.write:
        (HERE / "SHA256SUMS").write_text(manifest, encoding="utf-8")
    check((HERE / "SHA256SUMS").read_text(encoding="utf-8") == manifest, "source checksum mismatch")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
