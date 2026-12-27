#!/usr/bin/env python3
"""Run AXON's existing instruments serially. No non-loopback traffic by default."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import time

SOURCE = Path(__file__).resolve().parents[1]


def python_extension(build):
    name = "axon" + sysconfig.get_config_var("EXT_SUFFIX")
    for folder in (build, build / "lib", build / "lib64"):
        path = folder / name
        if path.is_file():
            return path
    return None


def python_instruments(quick=False, cuda=False, no_counters=False):
    flags = ["--json"] + (["--quick"] if quick else [])
    matrix_flags = flags + (["--no-counters"] if no_counters else [])
    for precision in ("32", "64"):
        yield "python", f"python-f{precision}.json", "benchmark_python.py", "--precision", precision, *matrix_flags
    for name in ("workloads", "fft"):
        yield "python", f"python-{name}.json", f"benchmark_python_{name}.py", *flags
    if cuda:
        yield "python", "python-device.json", "benchmark_python_device.py", *flags


def validate_python_file(name, doc):
    if name in ("python-f32.json", "python-f64.json"):
        from benchmark_python import validate_python
        count = validate_python(doc)
        if f"python-f{doc['precision']}.json" != name:
            raise ValueError("Python result precision mismatch")
        return count
    if name == "python-workloads.json":
        from benchmark_python_workloads import validate_workloads
        return validate_workloads(doc)
    if name == "python-fft.json":
        from benchmark_python_fft import validate_fft
        validate_fft(doc)
    elif name == "python-device.json":
        from benchmark_python_device import validate_device
        validate_device(doc)
    else:
        raise ValueError("unknown Python suite result")
    return len(doc["results"])


def instruments(build, providers, rpc_sweep=False):
    # Suite, output file, executable and its arguments. Keep setup and repetition
    # counts in the instrument so a direct invocation measures the same thing.
    yield "profile", "profile.txt", "axon_profile", "--inspect"
    yield "profile", "isolation.jsonl", "axon_rt_profile"
    yield "profile", "counters.txt", "axon_counters", "--iterations", "32"
    yield "memory", "seal.csv", "axon_memory_bench", "64"
    yield "memory", "pool.csv", "axon_pool_bench", "1"
    yield "memory", "remote.csv", "axon_local_pool_bench"
    yield "memory", "frame-batches.csv", "axon_local_pool_bench", "--frame-batches"
    yield "task", "slots.jsonl", "axon_slot_worker_bench"
    yield "task", "periodic.jsonl", "axon_periodic_bench", "--iterations", "1000"
    if len(os.sched_getaffinity(0)) >= 2:
        yield "task", "periodic-slot.jsonl", "axon_periodic_bench", "--slot", "--iterations", "1000"
        yield ("task", "periodic-recovery.jsonl", "axon_periodic_recovery_bench",
               "--backup-us", "250", "--iterations", "1000", "--window", "64")
    yield "task", "batch.csv", "axon_batch_bench"
    yield "local", "worker.jsonl", "axon_realtime_bench"
    yield "math", "numeric.csv", "axon_numeric_bench"
    yield "array", "array.jsonl", "axon_array_bench", "cpu", "300"
    yield "array", "compare.jsonl", "axon_array_bench", "compare", "300"
    yield "bulk", "requests.csv", "axon_request_timing"
    yield "bulk", "peer.csv", "axon_pool_peer_bench", "1"
    yield "bulk", "transport.csv", "integration", "bench"
    yield "bulk", "mtls.jsonl", "axon_bulk_network_bench", "bench"
    if rpc_sweep:
        for channels in (1, 2, 4, 8):
            yield "channels", f"mtls-{channels}.jsonl", "axon_bulk_network_bench", "bench", str(channels)
    if (build / "libaxon_openblas.so").is_file():
        providers.add("openblas")
    if (build / "libaxon_onemkl.so").is_file():
        providers.add("onemkl")
    for provider in sorted(providers):
        for op, n in [("matmul", "128"), ("rfft", "4096")]:
            if op == "rfft" and provider == "openblas":
                continue
            yield "math", f"{op}-{provider}.csv", "axon_numeric_provider_bench", op, "32", n, provider


def validate_recovery(row):
    def counts(record, keys):
        if not isinstance(record, dict) or any(type(record.get(k)) is not int or record[k] < 0 for k in keys):
            raise ValueError("invalid recovery counters")

    counts(row, ("iterations", "unpublished", "published_late", "deadline_misses", "verified",
                 "on_time_verified", "backup_wins", "backup_on_time", "duplicates"))
    n = row["iterations"]
    keys = ("skipped", "exhausted", "already_ready", "expired", "omitted", "computed")
    for lane in ("primary", "backup"):
        counts(row.get(lane), keys)
        if sum(row[lane][k] for k in keys) != n or row[lane]["omitted"]:
            raise ValueError("inconsistent recovery lane or injected omissions")
    backup = row["backup"]["computed"]
    primary = row["primary"]["computed"]
    if (row.get("dispatch") != "recovery" or n != 1000 or row.get("backup_us") != 250 or
            row.get("omit_primary_every") != 0 or row.get("window") != 64 or
            row["verified"] + row["unpublished"] != n or
            row["published_late"] + row["unpublished"] != row["deadline_misses"] or
            row["on_time_verified"] + row["deadline_misses"] != n or
            row["verified"] + row["duplicates"] != primary + backup or
            not row["backup_on_time"] <= row["backup_wins"] <= min(backup, row["verified"]) or
            row["verified"] - row["backup_wins"] > primary or
            row["backup_on_time"] > row["on_time_verified"] or
            row["backup_wins"] - row["backup_on_time"] > row["published_late"]):
        raise ValueError("inconsistent recovery results")


def validate(path):
    data = path.read_text()
    if not data.strip():
        raise ValueError(f"no output in {path.name}")
    if path.suffix == ".json":
        return validate_python_file(path.name, json.loads(data))
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in data.splitlines()]
        if not all(isinstance(r, dict) for r in rows):
            raise ValueError(f"invalid records in {path.name}")
        if path.stem == "periodic-recovery":
            if len(rows) != 1:
                raise ValueError("expected a single recovery sample")
            validate_recovery(rows[0])
        if path.stem in ("periodic", "periodic-slot"):
            mode = "slot" if path.stem == "periodic-slot" else "inline"
            if len(rows) != 1 or rows[0].get("dispatch") != mode:
                raise ValueError("unexpected periodic dispatch")
            row = rows[0]
            misses = ("skipped_releases", "expired_before_submission",
                      "expired_before_dispatch", "completed_late")
            counts = misses + ("on_time_verified", "deadline_misses", "verified",
                               "accepted_slots", "returned_slots")
            if any(type(row.get(k)) is not int or row[k] < 0 for k in counts) or (
                    row.get("iterations") != 1000 or
                    sum(row[k] for k in misses) != row["deadline_misses"] or
                    row["on_time_verified"] + row["deadline_misses"] != 1000 or
                    row["verified"] != row["on_time_verified"] + row["completed_late"] or
                    row["accepted_slots"] != row["returned_slots"] or
                    row["accepted_slots"] != (row["verified"] + row["expired_before_dispatch"]
                                               if mode == "slot" else 0)):
                raise ValueError("inconsistent periodic results")
        if path.stem.startswith("mtls"):
            width = int(path.stem.split("-")[1]) if "-" in path.stem else 1
            if [(r.get("bytes"), r.get("verified")) for r in rows] != [
                    (64, 500), (65536, 200), (1048576, 100), (4194304, 100)] or any(
                    r.get("channels") != width for r in rows):
                raise ValueError("incomplete verified RPC sample or incorrect channel count")
    elif path.suffix == ".csv":
        with path.open(newline="") as src:
            reader = csv.DictReader(src)
            rows = list(reader)
        if not rows or any(None in r or None in r.values() for r in rows):
            raise ValueError(f"incomplete table in {path.name}")
        if path.name == "frame-batches.csv":
            cases = {(str(i), str(b)) for i in range(1, 31) for b in (0, 1, 4, 8, 16, 32)}
            if len(rows) != len(cases) or {(r.get("sample"), r.get("frame_batch")) for r in rows} != cases:
                raise ValueError("incomplete frame batch sample")
    else:
        return len(data.splitlines())
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path, help="new directory for raw output and manifest")
    parser.add_argument("--suite", choices=["profile", "memory", "task", "local", "math", "array", "bulk",
                                            "channels", "python"],
                        action="append", help="repeat to select suites, channels (1/2/4/8) is opt-in")
    parser.add_argument("--quick", action="store_true", help="use short Python smoke protocols")
    parser.add_argument("--no-counters", action="store_true",
                        help="disable PMU access for --suite python")
    parser.add_argument("--cuda", action="store_true", help="include the Python device suite with --suite python")
    args = parser.parse_args()
    build = args.build.resolve(strict=True)
    extension = python_extension(build)
    want_python = "python" in (args.suite or ())
    if args.no_counters and set(args.suite or ()) != {"python"}:
        parser.error("--no-counters requires --suite python only")
    if args.cuda and not want_python:
        parser.error("--cuda requires --suite python")
    if want_python and not extension:
        parser.error("missing Python extension for this interpreter; build with AXON_WITH_PYTHON=ON")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    records = []
    report = dict(kernel=platform.release(), arch=platform.machine(), cpus=sorted(os.sched_getaffinity(0)),
                  runs=records, complete=False)
    manifest = out / "manifest.json"

    def save():
        manifest.write_text(json.dumps(report, indent=2) + "\n")

    save()
    jobs = list(instruments(build, {"axon"}, "channels" in (args.suite or ())))
    if want_python or (not args.suite and extension):
        jobs.extend(python_instruments(args.quick, args.cuda, args.no_counters))
    for suite, name, exe, *params in jobs:
        if args.suite and suite not in args.suite:
            continue
        binary = extension if suite == "python" else build / exe
        entry = dict(suite=suite, name=name, executable=exe, args=params, status="pending")
        records.append(entry)
        if not binary.is_file():
            if not args.suite and suite in ("local", "bulk"):
                entry["status"] = "unavailable"
                save()
                continue
            save()
            raise SystemExit(f"missing {exe}, build axon_benchmarks with the requested components")
        cmd = [str(binary), *params]
        env = None
        if suite == "python":
            tool = SOURCE / "tools" / exe
            entry["tool_sha256"] = hashlib.sha256(tool.read_bytes()).hexdigest()
            entry["extension"] = binary.name
            cmd = [sys.executable, "-B", str(tool), *params]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(binary.parent), os.getenv("PYTHONPATH")))))
        if exe in ("integration", "axon_bulk_network_bench"):
            cmd = ["bash", str(SOURCE / "tests/run.sh"), str(binary), str(SOURCE / "bulk.example.yaml"), *params]
        print(suite, name, flush=True)
        entry["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        start = time.monotonic()
        try:
            with (out / name).open("w") as log, (out / (name + ".err")).open("w") as err:
                if exe == "axon_numeric_provider_bench":
                    subprocess.run([str(binary), "--header"], check=True, stdout=log, stderr=err, timeout=10)
                subprocess.run(cmd, check=True, stdout=log, stderr=err, timeout=180, env=env)
            entry["rows"] = validate(out / name)
            entry["sha256"] = hashlib.sha256((out / name).read_bytes()).hexdigest()
            entry["status"] = "measured"
        except (OSError, ValueError, ImportError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            entry["status"] = "failed"
            print(f"{name} failed, see {name}.err ({exc})", file=sys.stderr)
        finally:
            entry["seconds"] = round(time.monotonic() - start, 3)
            save()
    report["complete"] = all(r["status"] in ("measured", "unavailable") for r in records)
    save()
    return int(not report["complete"])


if __name__ == "__main__":
    sys.exit(main())
