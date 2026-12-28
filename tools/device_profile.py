#!/usr/bin/env python3
"""Collect independent, reproducible local AXON trials. Never installs tuning caches."""
import argparse
import hashlib
import json
import platform
import random
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from device_legacy import check_pi, import_pi

SCHEMA = "axon.device-run.v1"
RULES = "axon.device-rules.v1"
# Limit optional retained integer series across all rounds, including traces.
MAX_RAW_VALUES = 1_000_000
MODES = ("direct", "heap", "legacy", "frame", "fixed", "local", "worker")
METRICS = ("frame_payload_bytes", "request_slots", "worker_workspace_bytes",
           "peak_managed_bytes", "peak_rss_kib", "faults", "context_switches",
           "prepare_ns", "worker_setup_ns", "warmup_ns", "first_observed_ns", "elapsed_ns")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def store(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(doc, output, indent=2, allow_nan=False)
        output.write("\n")


def target(name):
    require(isinstance(name, str) and re.fullmatch("[a-z0-9][a-z0-9-]{0,79}", name), "invalid target")
    return name


def schedule(settings):
    modes, depths, queues = (settings[k] for k in ("modes", "depths", "queues"))
    for items, choices in ((modes, MODES), (depths, (1, 4, 8)), (queues, (1, 4, 8, 32))):
        require(items and len(items) == len(set(items)) and set(items) <= set(choices), "invalid conditions")
    require(settings["side"] in (16, 32, 64) and settings["precision"] in (32, 64), "invalid GEMM")
    require(1 <= settings["rounds"] <= 100 and 1 <= settings["batches"] <= 10000, "invalid run length")
    require(type(settings["trace"]) is bool, "invalid trace setting")
    cases = [("direct", 1, 0)] if "direct" in modes else []
    if set(modes) - {"direct"}:
        require(max(depths) <= max(queues), "largest queue cannot hold requested depths")
        cases += [(m, d, q) for m in modes if m != "direct" for d in depths for q in queues if q >= d]
    rng = random.Random(settings["seed"])
    require(type(settings.get("raw", False)) is bool, "invalid raw setting")
    if settings.get("raw"):
        values = sum(d * len(timing_series(m, settings["trace"])) for m, d, _ in cases)
        require(values * settings["rounds"] * settings["batches"] <= MAX_RAW_VALUES,
                "too many raw timing values, split the workload into smaller records")
    for round_id in range(1, settings["rounds"] + 1):
        rng.shuffle(cases)
        for mode, depth, queue in cases:
            yield round_id, mode, depth, queue


def read_json(exe, *args):
    proc = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, timeout=600)
    if proc.returncode:
        raise ValueError(f"{exe.name} exit {proc.returncode}")
    return json.loads(proc.stdout)


def thermal(h):
    def value(path):
        try:
            return int(Path(path).read_text().strip())
        except (ValueError, OSError):
            return None
    cpu = h["allowed_cpus"][0]
    return {"frequency_khz": value(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"),
            "zone0_millicelsius": value("/sys/class/thermal/thermal_zone0/temp")}


def distribution(samples):
    times = sorted(samples)
    require(times and all(type(x) is int and x >= 0 for x in times), "invalid measurement")
    return {f"p{q}": times[(len(times)*q - 1)//100] for q in (50, 95, 99, 100)}


def timing_series(mode, trace):
    series = ["observed_ns"]
    if trace:
        series.extend(["callback_ns", "collection_ns", "verify_ns"])
        if mode != "worker":
            series.append("compute_ns")
        if mode != "direct":
            series.append("post_to_result_ns" if mode == "worker" else "post_to_handler_ns")
    return series


def summarize(raw, settings, case, h):
    _, mode, depth, queue = case
    for k in ("hardware_key", "runtime_build", "math_build"):
        require(raw[k] == h[k], "build or allowed hardware changed")
    require((raw["mode"], raw["depth"], raw["queue"], raw["side"], raw["precision"]) ==
            (mode, depth, queue, settings["side"], settings["precision"]), "workload mismatch")
    series = timing_series(mode, settings["trace"])
    if settings["trace"]:
        require(0 <= raw["first_callback_ns"] <= raw["first_observed_ns"], "invalid first callback")
        require(all(t == c + w for t, c, w in zip(raw["observed_ns"], raw["callback_ns"],
                                                   raw["collection_ns"])), "completion time disagreement")
    count = depth * settings["batches"]
    require(all(len(raw[name]) == count for name in series), "incomplete request log")
    return dict({name: raw[name] for name in METRICS}, kernel=raw["kernel"], requests=count,
                first_callback_ns=raw.get("first_callback_ns"),
                over_1ms=sum(x > 1_000_000 for x in raw["observed_ns"]),
                timing={name: distribution(raw[name]) for name in series}, source_sha256=digest(canonical(raw)))


def collect(args):
    settings = {k: getattr(args, k) for k in ("side", "precision", "depths", "queues", "modes",
                                              "rounds", "batches", "seed", "trace")}
    if getattr(args, "raw", False):
        settings["raw"] = True
    cases = list(schedule(settings))
    name = target(args.target)
    build = args.build.resolve()
    h = read_json(build / "axon_profile", "--inspect", "--json")
    bench = build / "axon_device_bench"
    trial = dict(schema=SCHEMA, target=name, status="complete", settings=settings, hardware=h,
                 started=datetime.now(timezone.utc).isoformat(), kernel=platform.release(),
                 benchmark_sha256=digest(bench.read_bytes()), runs=[])
    # Keep a target-scoped boot token for independent validation rounds.
    try:
        trial["boot"] = digest(name.encode() + Path("/proc/sys/kernel/random/boot_id").read_bytes())
    except OSError:
        trial["boot"] = None
    observations = defaultdict(list)
    for case in cases:
        i, mode, depth, queue = case
        row = dict(round=i, mode=mode, depth=depth, queue=queue)
        try:
            row["before"] = thermal(h)
            raw = read_json(bench, "--mode", mode, "--precision", args.precision, "--side", args.side,
                            "--depth", depth, "--queue", queue or 1, "--batches", args.batches,
                            *(["--trace"] if args.trace else []))
            row["after"] = thermal(h)
            row.update(summarize(raw, settings, case, h))
            if settings.get("raw"):
                row["raw"] = raw
            observations[case[1:]].extend(raw["observed_ns"])
        except (ValueError, OSError, KeyError, subprocess.TimeoutExpired) as e:
            trial["status"] = "incomplete"
            row["failure"] = type(e).__name__
            print(f"failed {case}: {e}", file=sys.stderr)
        trial["runs"].append(row)
    require(digest(bench.read_bytes()) == trial["benchmark_sha256"], "benchmark changed during collection")
    trial["aggregate"] = [dict(mode=m, depth=d, queue=q, requests=len(times),
                               observed_ns=distribution(times))
                          for (m, d, q), times in sorted(observations.items())]
    trial["digest"] = digest(canonical(trial))
    return trial


def check_times(t):
    values = [t[name] for name in ("p50", "p95", "p99", "p100")]
    require(all(type(x) is int and x >= 0 for x in values) and values == sorted(values), "bad percentiles")


def check(doc):
    if doc["schema"] == "axon.device-history.v1":
        check_pi(doc)
        return doc["summary"]["requests"]
    require(doc["schema"] == SCHEMA and doc["hardware"]["schema"] == "axon.inspect.v1", "unknown schema")
    target(doc["target"])
    require(re.fullmatch(r"[a-f0-9]{64}", doc["benchmark_sha256"]) and
            (doc["boot"] is None or re.fullmatch(r"[a-f0-9]{64}", doc["boot"])), "invalid trial identity")
    require(doc["digest"] == digest(canonical({k: v for k, v in doc.items() if k != "digest"})),
            "record checksum mismatch")
    s = doc["settings"]
    cases = list(schedule(s))
    require(len(cases) == len(doc["runs"]), "missing trials")
    failures = 0
    groups = defaultdict(list)
    for case, row in zip(cases, doc["runs"]):
        require(tuple(row[k] for k in ("round", "mode", "depth", "queue")) == case, "trial order mismatch")
        if "failure" in row:
            require("raw" not in row, "unexpected raw data on failed trial")
            failures += 1
            continue
        _, m, d, _ = case
        require(("raw" in row) == s.get("raw", False), "raw measurement missing or unexpected")
        if "raw" in row:
            expected = summarize(row["raw"], s, case, doc["hardware"])
            require(canonical({k: row[k] for k in expected}) == canonical(expected),
                    "raw data does not reproduce trial summary")
        require(re.fullmatch(r"[a-f0-9]{64}", row["source_sha256"]) and
                isinstance(row["kernel"], str) and row["kernel"], "missing measurement identity")
        size = s["side"]**2 * (s["precision"]//8)
        require(all(type(row[k]) is int and row[k] >= 0 for k in METRICS), "invalid memory or timing")
        expected = 0 if m in ("direct", "heap") else 524288 if m == "legacy" else size*d*(2 if m == "worker" else 1)
        require(row["frame_payload_bytes"] == expected and
                row["request_slots"] == (d+1 if m in ("fixed", "local", "worker") else 0) and
                row["worker_workspace_bytes"] == (size*3 if m == "worker" else 0), "storage mismatch")
        require(row["requests"] == d*s["batches"] and 0 <= row["over_1ms"] <= row["requests"],
                "request count mismatch")
        require(row["elapsed_ns"] > 0 and row["timing"]["observed_ns"]["p100"] <= row["elapsed_ns"],
                "invalid elapsed time")
        require(set(row["timing"]) == set(timing_series(m, s["trace"])), "trace mismatch")
        for series in row["timing"].values():
            check_times(series)
        groups[case[1:]].append(row)
    require(doc["status"] == ("incomplete" if failures else "complete"), "completion mismatch")
    for item in doc["aggregate"]:
        rows = groups.pop((item["mode"], item["depth"], item["queue"]))
        require(sum(row["requests"] for row in rows) == item["requests"], "aggregate count mismatch")
        check_times(item["observed_ns"])
        if s.get("raw"):
            combined = distribution(t for row in rows for t in row["raw"]["observed_ns"])
            require(item["observed_ns"] == combined, "raw aggregate mismatch")
        for k, x in item["observed_ns"].items():
            values = [row["timing"]["observed_ns"][k] for row in rows]
            require(min(values) <= x <= max(values) and (k != "p100" or x == max(values)), "aggregate mismatch")
    require(not groups, "missing aggregate")
    return sum(item["requests"] for item in doc["aggregate"])


def overview(doc):
    n = check(doc)
    print(f"{doc['target']} {doc['status']} {n} requests")
    for item in doc.get("aggregate", []):
        key = ("mode", "depth", "queue")
        elapsed = sum(row["elapsed_ns"] for row in doc["runs"] if "failure" not in row
                      and all(row[k] == item[k] for k in key))
        print(f"{item['mode']:7} depth={item['depth']} queue={item['queue']} "
              f"p99_us={item['observed_ns']['p99']/1000:.3f} req_s={item['requests']*1e9/elapsed:.1f}")


def check_periodic(doc):
    """Replay absolute-period accounting from axon_periodic_bench --samples."""
    raw = doc["samples"]
    marks = raw["outcomes"]
    period, count = doc["period_ns"], doc["iterations"]
    require(type(period) is int and period > 0 and type(count) is int and 0 < count <= 1_800_000,
            "invalid period or release count")
    require(type(doc["guard_us"]) is int and 0 <= doc["guard_us"]*1000 < period,
            "invalid spin guard")
    require(isinstance(marks, str) and len(marks) == count and set(marks) <= set("SRELO"),
            "invalid outcomes")
    require(doc["dispatch"] in ("slot", "inline"), "invalid dispatch")
    skipped, rejected, expired, late, ontime = (marks.count(key) for key in "SRELO")
    verified = late + ontime
    slots = verified + expired if doc["dispatch"] == "slot" else 0
    require(doc["dispatch"] == "slot" or not expired, "inline execution cannot expire in queue")
    tally = dict(skipped_releases=skipped, expired_before_submission=rejected,
                 expired_before_dispatch=expired, completed_late=late, on_time_verified=ontime,
                 verified=verified, accepted_slots=slots, returned_slots=slots,
                 deadline_misses=count - ontime,
                 max_consecutive_misses=max(map(len, marks.split("O"))))
    for key, value in tally.items():
        require(type(doc[key]) is int and doc[key] == value, "periodic outcome mismatch: " + key)
    # One wait can skip several releases. Its reported delay is relative to
    # the *first* pending release, prior to skipping. A final wait can span
    # the entire remainder of the measurement.
    waits = count - skipped + int(marks.endswith("S"))
    for key, expected in (("resume_delay_ns", waits), ("release_delay_ns", waits),
                          ("queue_ns", slots), ("service_ns", verified),
                          ("scheduled_to_completion_ns", verified)):
        values = raw[key]
        require(isinstance(values, list) and len(values) == expected and
                all(type(x) is int and x >= 0 for x in values), "bad periodic series: " + key)
        summary = None
        if expected:
            ordered = sorted(values)
            summary = dict(count=expected, max=ordered[-1])
            for rank, label in ((500, "p50"), (990, "p99"), (999, "p999")):
                summary[label] = ordered[(expected*rank - 1)//1000]
        require(doc[key] == summary, "periodic percentile mismatch: " + key)
    index = done = queued = 0
    for resume, delay in zip(raw["resume_delay_ns"], raw["release_delay_ns"]):
        require(resume <= delay + doc["guard_us"]*1000, "resume after release")
        remaining = count - index
        jump = min(remaining, delay // period)
        require(marks[index:index+jump] == "S"*jump, "skipped release mismatch")
        index += jump
        if index == count:
            break
        state = marks[index]
        require(state != "S", "unexpected skipped release")
        index += 1
        if state in "LO":
            wall = raw["scheduled_to_completion_ns"][done]
            queue = raw["queue_ns"][queued] if slots else 0
            require((wall >= period) == (state == "L") and
                    wall >= delay % period + queue + raw["service_ns"][done], "completion time mismatch")
            done += 1
        if slots and state != "R":
            queued += 1
    require(index == count and done == verified and queued == slots, "incomplete periodic replay")
    return tally


def verify_rules(file, root):
    """Verify each manually proposed, fixed-pool GEMM hint against paired trials."""
    table = json.loads(file.read_text())
    require(table["schema"] == RULES and target(table["target"]) == file.stem and
            re.fullmatch(r"[a-f0-9]{16}", table["hardware_key"]), "invalid rule identity")
    require(1 <= len(table["rules"]) <= 256, "invalid rule count")
    identities = set()
    for rule in table["rules"]:
        profile = rule["profile"]
        require(profile in ("latency", "throughput") and rule["side"] in (16, 32, 64)
                and rule["precision"] in (32, 64), "invalid profile or shape")
        identity = (profile, rule["side"], rule["precision"])
        require(identity not in identities, "duplicate recommendation")
        identities.add(identity)
        depth, queue = rule["depth"], rule["queue"]
        require(depth in (1, 4, 8) and queue in (1, 4, 8, 32) and queue >= depth, "invalid capacity")
        require(type(rule["max_p99_ns"]) is int and type(rule["max_managed_bytes"]) is int,
                "missing service limits")
        boots, gains, environment = set(), [], None
        for key in rule["evidence"]:
            require(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", key), "invalid evidence identifier")
            doc = json.loads((root / file.stem / (key + ".json")).read_text())
            require(check(doc) and doc["status"] == "complete" and doc["target"] == table["target"],
                    "only complete device measurements qualify")
            h, s = doc["hardware"], doc["settings"]
            require(all(h[k] == table[k] for k in ("hardware_key", "runtime_build", "math_build")),
                    "device or build mismatch")
            kernels = {row["kernel"] for row in doc["runs"] if row["mode"] == "fixed"}
            require(len(kernels) == 1, "fixed-pool kernel changed during comparison")
            config = (doc["kernel"], doc["benchmark_sha256"], s["batches"], tuple(h["allowed_cpus"]), kernels)
            require(environment is None or environment == config, "different measurement conditions")
            environment = config
            require(not s["trace"] and s["rounds"] >= 5 and s["batches"] >= 100 and
                    (s["precision"], s["side"]) == (rule["precision"], rule["side"]), "insufficient trial")
            require(doc["boot"] and doc["boot"] not in boots, "independent boots required")
            boots.add(doc["boot"])
            rows = {(row["round"], row["depth"], row["queue"]): row
                    for row in doc["runs"] if row["mode"] == "fixed"}
            scores = []
            for i in range(1, s["rounds"] + 1):
                require((i, 1, 1) in rows and (i, depth, queue) in rows, "missing paired reference")
                a, b = rows[i, 1, 1], rows[i, depth, queue]
                p99 = b["timing"]["observed_ns"]["p99"]
                require(0 < p99 <= rule["max_p99_ns"] and b["peak_managed_bytes"] <= rule["max_managed_bytes"],
                        "service limit exceeded")
                if profile == "latency":
                    require(a["timing"]["observed_ns"]["p99"] > 0, "missing baseline latency")
                    scores.append(1 - p99 / a["timing"]["observed_ns"]["p99"])
                else:
                    scores.append(depth * a["elapsed_ns"] / b["elapsed_ns"] - 1)
            require(statistics.median(scores) > 0, "inconsistent improvement")
            gains.extend(scores)
        require(len(boots) >= 3 and statistics.median(gains) >= .05, "unconfirmed recommendation")


def index(root, verify):
    lines = ["# Device measurements", "", "| Target | Record | Status | Requests |", "|---|---|---|---:|"]
    for path in sorted(root.glob("*/*.json")):
        doc = json.loads(path.read_text())
        requests = check(doc)
        require(path.parent.name == doc["target"] and re.fullmatch(r"[0-9]{8}(T[0-9]{6}Z)?\.json", path.name),
                "use <target>/<UTC>.json")
        lines.append(f"| {doc['target']} | [{path.stem}]({path.relative_to(root)}) | {doc['status']} | {requests} |")
    content = "\n".join(lines) + "\n"
    page = root / "INDEX.md"
    if verify:
        require(page.read_text() == content, "stale index")
    else:
        page.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    links = sub.add_parser("adaptive-links", help="join three matching adaptive PCIe runs offline")
    links.add_argument("inventory", type=Path)
    links.add_argument("captures", type=Path, nargs=3, metavar="JSONL")
    adaptive = sub.add_parser("adaptive", help="read local topology, optional single GPU, no tuning")
    adaptive.add_argument("--inspect", required=True, type=Path, help="path to axon_profile")
    adaptive.add_argument("--gpu", help="physical nvidia-smi index or GPU UUID")
    run = sub.add_parser("run")
    run.add_argument("build", type=Path)
    run.add_argument("file", type=Path)
    run.add_argument("--target", required=True)
    run.add_argument("--side", type=int, default=16)
    run.add_argument("--precision", type=int, default=32)
    run.add_argument("--depths", type=int, nargs="+", default=[1, 4, 8])
    run.add_argument("--queues", type=int, nargs="+", default=[8])
    run.add_argument("--modes", nargs="+", default=list(MODES))
    run.add_argument("--rounds", type=int, default=5)
    run.add_argument("--batches", type=int, default=120)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--trace", action="store_true")
    run.add_argument("--raw", action="store_true",
                     help="retain and verify per-request timings (up to 1,000,000 values)")
    legacy = sub.add_parser("import")
    legacy.add_argument("directory", type=Path)
    legacy.add_argument("file", type=Path)
    sub.add_parser("check").add_argument("file", type=Path)
    sub.add_parser("check-periodic", help="verify axon_periodic_bench --samples JSON").add_argument("file", type=Path)
    review = sub.add_parser("review")
    review.add_argument("file", type=Path)
    review.add_argument("root", type=Path)
    page = sub.add_parser("index")
    page.add_argument("root", type=Path)
    page.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.command == "adaptive-links":
        from adaptive_device import link_profile
        print(json.dumps(link_profile(args.inventory, args.captures), sort_keys=True))
        return 0
    if args.command == "adaptive":
        from adaptive_device import snapshot
        print(json.dumps(snapshot(args.inspect, args.gpu), sort_keys=True))
        return 0
    if args.command == "check-periodic":
        print(json.dumps(check_periodic(json.loads(args.file.read_bytes())), sort_keys=True))
        return 0
    if args.command == "review":
        verify_rules(args.file, args.root)
        return 0
    if args.command == "index":
        index(args.root, args.check)
        return 0
    if args.command == "check":
        doc = json.loads(args.file.read_text())
    else:
        require(not args.file.exists(), "choose a new output file")
        doc = import_pi(args.directory) if args.command == "import" else collect(args)
        check(doc)
        store(args.file, doc)
    overview(doc)
    return int(doc["status"] == "incomplete")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"device_profile: {exc}")
