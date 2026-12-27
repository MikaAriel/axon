#!/usr/bin/env python3
"""Validate recorded outputs and reconstruct timing tables. No GPU or NumPy required."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
ROOT = BENCH.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python"), str(BENCH / "python-fleet-20261227")]
import device_profile
import execution_profile
import profile_catalog
import python_profile
import rt_scaling
from _axon_panels import digest
from summarize import collect, check, read


def replay_ids(host, rows):
    if host == "spark":
        for r in rows[0]:
            checks = r["checks"]
            check([s["reason"] for s in checks] == ["local", "cached", "cache_only"]
                  and checks[0]["variant"] == checks[1]["variant"] == r["winner"]
                  and checks[0]["calls"] == checks[1]["calls"] == checks[2]["calls"] - 1
                  and all(s["verified"] for s in checks), "Spark panel replay")
            yield r["fingerprint"], r["winner"], checks[0]["calls"]
    elif host == "rt":
        for r in rows[0]["checks"]:
            s = r["selection"]
            check([x["reason"] for x in s] == ["local", "cached"] and r["changed_calls_miss"]
                  and all(x["verified"] and x["variant"] == s[0]["variant"] for x in s), "RT panel replay")
            yield r["source"], s[0]["variant"], r["calls"]
    else:
        for r in rows:
            check(r["reason"] == "local" and r["reuse"] == "cached" and r["cache_only"]
                  and r["verified_outputs"] == 3, "panel replay")
            yield r["fingerprint"], r["winner"], r["calls"]


def panels(host, row, load):
    expected = list(replay_ids(host, [load(x) for x in row["panel_checks"]]))
    matched = set()
    for path in row["panels"]:
        d = load(path)
        data = profile_catalog.read_record(BENCH, BENCH / path, "panel")
        key, run = d["key"], d["runs"][0]
        bits, calls = key["precision"], key["calls"]
        check(key["policy"] == "auto" and key["a"] == key["b"] == [128, 128]
              and key["offsets"] == [0, 0, 0] and data["evidence"]["scope"] == "local",
              "panel protocol")
        check(any(run["boot"] == p["boot_token"] and
                  all(key[x] == p["conditions"][y] for x, y in (
                      ("runtime", "runtime_build_id"), ("math", "math_build_id"),
                      ("kernel", "kernel_release"), ("affinity", "allowed_cpus"), ("numpy", "numpy")))
                  and key["hardware"]["hardware_key"] == p["conditions"]["hardware_key"]
                  for p in (load(i["profile"]) for i in row["python"])), "panel environment mismatch")
        check((d["fingerprint"], d["winner"], calls) in expected, "missing panel replay")
        matched.add((bits, calls))
        def samples(name):
            values = run["rows"][name]["execute_ns"]
            check(len(values) == 21, "wrong panel sample count")
            return median(values)
        plain, chosen = samples("plain"), samples(d["winner"])
        yield dict(host=host, cpu=key["affinity"][0], bits=bits, calls=calls, variant=d["winner"],
                   plain_ns=plain, selected_ns=chosen, reduction_pct=round((1 - chosen / plain) * 100, 3),
                   panel_prepare_ns=run["rows"][d["winner"]]["prepare_ns"], source=path)
    check(len(expected) == len(row["panels"]) == 4 and matched == {(b, c) for b in (32, 64)
          for c in (1000, 10000)}, "missing panel condition")


def resident(row, load):
    expected = {load(i["profile"])["target"]: load(i["fp64"])["gpu"]["name"]
                for i in row["python"] if "fp64" in i}
    for item in row["resident"]:
        name = item["target"]
        gpu = expected.pop(name)
        for label, budget in (("default", 50000), ("extended", 1000000)):
            d = load(item[label])
            if label == "extended" and "budget_record" in item:
                evidence = load(item["budget_record"])
                check(evidence["prepare_budget_us"] == budget and evidence["initial"] == d["choice"]
                      and evidence["second"] == d["reuse"], "wrong calibration receipt")
            else:
                check(d.get("prepare_budget_us", 50000) == budget, "wrong calibration budget")
            check(d["device"] == gpu and d["side"] == 128 and d["precision"] == 32
                  and d["calls"] == 100 and d["expected_calls"] == 10000
                  and d["sentinel_preserved"] and d["output_verified"], "resident verification")
            choices = d.get("choices") or d.get("lookups") or [d["choice"], d["reuse"]]
            check([x["reason"] for x in choices] in (["measured", "cached"],
                  ["measured", "cached", "cached"], ["time_budget", "measured", "cached"])
                  and choices[-1]["calibration_ns"] == 0 and choices[-1]["cache"] == "hit",
                  "unexpected resident calibration path")
            graph = d["graph"]
            check(graph["mode"] == choices[-1]["graph_mode"] == choices[-2]["graph_mode"]
                  and graph["captures"] == int(graph["mode"] == "replay")
                  and graph["capture_failures"] == 0
                  and graph["chained_calls"] + graph["replay_calls"] == d["calls"], "invalid graph execution")
            for stage in ("prep_bytes", "repeat_bytes"):
                check(set(d[stage]) == {"h2d_bytes", "d2h_bytes", "d2d_bytes", "host_copy_bytes", "mapped_bytes"}
                      and all(v == 0 for v in d[stage].values()), "unexpected transfer")
            yield dict(target=name, gpu=gpu, budget_us=budget, cold_reason=choices[0]["reason"],
                       cold_prepare_ns=choices[0]["prepare_ns"], cache_hit_ns=choices[-1]["prepare_ns"],
                       mode=graph["mode"], calls=d["calls"], transferred_bytes=0, source=item[label])
    check(not expected, "missing GPU")


def small_board(row, load, counts, results):
    bits, sides, builds, boots = set(), set(), set(), set()
    for item in row["python"]:
        doc = load(item["profile"])
        python_profile.check(doc)
        check(not doc["conditions"]["blas"] and not doc["quick"] and "replay" not in item,
              "unverified BLAS must stay measurement-only")
        try:
            python_profile.review([doc], local=True)
        except ValueError as error:
            check(str(error) == "unverified active BLAS", "unexpected policy rejection")
        else:
            raise ValueError("unverified BLAS obtained a local policy")
        boots.add(doc["boot_token"])
        builds.add((doc["conditions"]["runtime_build_id"], doc["conditions"]["math_build_id"]))
        for sample in doc["measurements"].values():
            check(sample["rows"] == sample["cols"] == sample["k"] == 32
                  and sample["batch"] == 1 and not sample["counters_requested"]
                  and sample["break_even"]["counts"] == [1, 10, 100], "board Python workload")
            bits.add(sample["precision"])
            times = {key + "_ns": sample["results"][key]["median_ns_per_product"]
                     for key in ("numpy", "direct", "prepared", "runtime_auto")}
            results.append(dict(bits=sample["precision"], kernel=sample["kernel"], **times,
                                source=item["profile"]))
    for path in row["devices"]:
        doc = load(path)
        check(doc["settings"]["precision"] == 32 and not doc["hardware"]["neon"]
              and doc["settings"]["raw"], "board device workload")
        counts["board_requests"] += device_profile.check(doc)
        sides.add(doc["settings"]["side"])
        builds.add((doc["hardware"]["runtime_build"], doc["hardware"]["math_build"]))
    check(bits == {32, 64} and sides == {16, 32, 64} and len(builds) == len(boots) == 1
          and None not in boots, "incomplete board sweep")
    d = load(row["deadline"])
    check(d["verified"] and d["side"] == d["precision"] == 32 and d["timing"]["deadline_us"] == 1000
          and d["stats"] == d["final"] and len(d["elapsed_ns"]) == d["n"] == 1000
          and sum(t >= d["timing"]["deadline_us"] * 1000 for t in d["elapsed_ns"]) == d["timing"]["misses"],
          "board deadline mismatch")
    counts["board_timeouts"] = d["timing"]["misses"]


def local_policies(index, load):
    """Rebuild local exports under their original keys and boot restrictions."""
    for host, row in index.items():
        for family, api in (("python", python_profile), ("execution", execution_profile)):
            for item in row[family]:
                doc = load(item["profile"])
                device_profile.target(doc["target"])
                yield Path(host, family, doc["target"] + ".json"), api.review([doc], local=True)
        for source in row["panels"]:
            panel = load(source)
            yield Path(host, "panels", f'panel-{digest(panel["key"])}.json'), panel


def device_tests(logs, targets):
    check(logs["script"] == "tests/python_device_test.py"
          and re.fullmatch("[0-9a-f]{64}", logs["script_sha256"])
          and set(logs["results"]) == targets, "device test coverage")
    for target, log in logs["results"].items():
        cases, separator, report = log.partition("\n" + "-" * 70 + "\n")
        check(separator and re.fullmatch(r"Ran 18 tests in [0-9.]+s\n\nOK", report), target)
        if cases != "." * 18:
            names = re.findall(r"^(test_\w+) \(.+\) \.\.\. ok$", cases, re.MULTILINE)
            check(len(cases.splitlines()) == len(set(names)) == 18
                  and "test_direct_cublas_hardware" in names, target)
    return len(targets) * 18


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="regenerate CSVs and checksums")
    ap.add_argument("--export-local", type=Path, help="rebuild boot-bound policies in a new directory")
    args = ap.parse_args()
    index = read(HERE / "index.json")
    check(set(index) == {"v100", "rtx2080ti", "rt", "xeon", "spark", "pi"}, "missing system")
    sources = {HERE / "index.json", HERE / "verify.py", BENCH / "python-fleet-20261227/summarize.py"}
    cache = {}

    def load(name):
        path = (BENCH / name).resolve()
        check(path.is_relative_to(BENCH) and path.suffix == ".json", "invalid source")
        if path not in cache:
            cache[path] = read(path)
            sources.add(path)
        return cache[path]

    pi = index.pop("pi")
    tables, counts = collect(index, load)
    for host, row in index.items():
        tables["panels"].extend(panels(host, row, load))
        tables["resident"].extend(resident(row, load))
    counts["device_tests"] = device_tests(load(HERE.name + "/device-tests.json"),
                                          {r["target"] for r in tables["device"]})
    initial = load(HERE.name + "/resident/initial-checks.json")
    check(set(initial) == {r["target"] for r in tables["resident"] if r["cold_reason"] == "time_budget"}
          and all(r["outcome"] == "AssertionError" and '"cached"' in r["assertion"]
                  for r in initial.values()), "initial cache miss evidence")
    counts["initial_cache_failures"] = len(initial)
    policies = dict(local_policies(index, load))
    counts["local_policies"] = len(policies)
    small_board(pi, load, counts, tables["board"])
    scaling = load(index["rt"]["scaling"])
    rt_scaling.validate(scaling)
    counts["rt_periods"] = sum(r["scheduled"] for r in scaling["summary"])
    counts["rt_misses"] = sum(r["deadline_misses"] for r in scaling["summary"])
    rt = load(index["rt"]["deadline"])
    check(not rt["periodic"] and sorted(r["bits"] for r in rt["trials"]) == [32, 64]
          and all(r["verified"] == 10000 and r["unchanged_allocator_stats"] and r["side"] == 32
                  and r["deadline_us"] == r["timing"]["deadline_us"] == 1000
                  and r["timing"]["misses"] == len(r["timeout_indices"]) for r in rt["trials"]), "RT timing")
    counts["rt_python_timeouts"] = sum(r["timing"]["misses"] for r in rt["trials"])
    counts["systems"] += 1
    counts.update(panels=len(tables["panels"]),
                  resident_checks=len(tables["resident"]), board_profiles=len(pi["python"]))
    counts["observations"] = (counts["profiles"] + counts["board_profiles"] + counts["panels"]
                              + counts["gpus"] + len(pi["devices"]) + 1)
    check(all(counts[k] == v for k, v in dict(systems=6, gpus=6, profiles=29, outputs=216, suites=7,
              fft_cases=280, timed_graph_calls=144000, activation_calls=18000, rt_controls=2, trials=1056,
              panels=20, resident_checks=12, board_requests=23400, rt_periods=200000, board_profiles=2,
              observations=61, local_policies=55, device_tests=108, initial_cache_failures=4).items()),
          f"incomplete measurement set {counts}")

    def verify(path, data):
        if args.write:
            path.write_bytes(data)
        check(path.read_bytes() == data, f"changed {path.name}")

    for name, rows in tables.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = HERE / (name + ".csv")
        verify(path, buf.getvalue().encode())
        sources.add(path)
    hashes = "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
                     for p in sorted(sources))
    verify(HERE / "SHA256SUMS", hashes.encode())
    if args.export_local:
        args.export_local.mkdir(mode=0o700, parents=True, exist_ok=False)
        for key, doc in policies.items():
            file = args.export_local / key
            file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with file.open("x", encoding="utf-8") as output:
                json.dump(doc, output, sort_keys=True, indent=2, allow_nan=False)
                output.write("\n")
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
