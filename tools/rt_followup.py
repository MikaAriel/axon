#!/usr/bin/env python3
"""Run and audit fixed-slot producers. VM qualification requires a matching host observation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import secrets
import subprocess
import sys
import tempfile
import time

import rt_vm
from rt_network import parse_cpus
from rt_scaling import THREAD_ENV, digest, natural, optional, require, schedule, utc

SCHEMA = "axon.rt-followup-series.v1"
COUNT = ("scheduled", "cpu_on_time", "cpu_late", "skipped", "busy", "expired_submit",
         "accepted", "returned", "expired_dispatch", "pending", "worker_late", "service_late",
         "stale", "fresh", "joint_on_time", "required_misses", "producer_cpp_allocations",
         "producer_minor_faults", "producer_major_faults")
CHECKPOINT = ("checkpoint_checks", "checkpoint_missed", "checkpoint_returns", "checkpoint_fresh",
              "checkpoint_over_guard")


def fingerprint(doc):
    return hashlib.sha256(json.dumps({k: v for k, v in doc.items() if k != "fingerprint"},
                                     sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def signed(doc):
    return dict(doc, fingerprint=fingerprint(doc))


def accelerator(text):
    device = int(text)
    if device < 0:
        raise argparse.ArgumentTypeError("CUDA requires a nonnegative device index")
    return device


def hypervisor_visible():
    flags = optional("/proc/cpuinfo") or ""
    product = optional("/sys/class/dmi/id/product_name") or ""
    return bool(optional("/sys/hypervisor/type") or
                re.search(r"^flags\s*:.*\bhypervisor\b", flags, re.M) or
                re.search(r"KVM|QEMU|VMware|Virtual Machine|VirtualBox", product, re.I))


def plan(p):
    cpus = p["cpus"]
    require(1 <= len(cpus) <= 4 and natural(p, "worker_cpu") < 65536 and p["worker_cpu"] not in cpus,
            "choose 1..4 producers and a separate worker CPU")
    for key, lo, hi in (("iterations", 1, 1800000), ("slots", 1, 64), ("period_us", 1, 1000000),
                        ("freshness_us", 1, 10000000), ("guard_us", 0, p["period_us"]-1),
                        ("sim_delay_us", 0, 1000000), ("lead_ms", 100, 60000)):
        require(lo <= natural(p, key) <= hi, "invalid " + key)
    for name in ("rt", "required"):
        require(type(p[name]) is bool, "invalid mode")
    if "collect_us" in p:
        require(natural(p, "collect_us") < p["period_us"] - p["guard_us"],
                "collection must precede the next guard")
    require(type(p["device"]) is int and -1 <= p["device"] <= 2**31-1
            and (p["device"] < 0 or p["sim_delay_us"] == 0), "invalid accelerator")
    require(p["target"] in ("unknown", "vm", "bare-metal") and p["thread_env"] == THREAD_ENV
            and p["load"] in ("none", "memory", "network", "cuda", "mixed"), "unknown protocol")
    return schedule(cpus, p["counts"], p["rounds"])


def verify_worker(row, cpu, start, p):
    expected = dict(schema="axon.rt-followup.v1", backend="cuda" if p["device"] >= 0 else "simulation",
                    cpu=cpu, origin_mono_ns=start, scheduled=p["iterations"], worker_normal=True,
                    fifo=50 if p["rt"] else 0, lock_current=p["rt"])
    for name in ("device", "worker_cpu", "slots", "period_us", "guard_us", "freshness_us",
                 "sim_delay_us", "required"):
        expected[name] = p[name]
    for key, value in expected.items():
        require(type(row[key]) is type(value) and row[key] == value, "worker mismatch: " + key)
    require(type(row["rt_kernel"]) is bool and (not p["rt"] or row["rt_kernel"]), "missing RT kernel")
    require(natural(row, "slot_bytes") > 0 and natural(row, "end_mono_ns") >=
            start+p["iterations"]*p["period_us"]*1000, "measurement ended early")
    for key in COUNT + ("max_queue_ns", "max_service_ns"):
        natural(row, key)
    n = row["scheduled"]
    require(n == row["skipped"] + row["cpu_on_time"] + row["cpu_late"] and
            n == row["skipped"] + row["busy"] + row["expired_submit"] + row["accepted"] and
            row["accepted"] == row["returned"] + row["pending"] and row["pending"] <= p["slots"] and
            row["returned"] == row["fresh"] + row["worker_late"] + row["expired_dispatch"] + row["stale"] and
            row["service_late"] <= row["worker_late"] and
            max(0, row["fresh"] - row["cpu_late"]) <= row["joint_on_time"] <=
            min(row["cpu_on_time"], row["fresh"]) and
            row["required_misses"] == n - row["joint_on_time" if p["required"] else "cpu_on_time"],
            "inconsistent release counts")
    for name, count, late, deadline in (
            ("cpu_completion_ns", n-row["skipped"], row["cpu_late"], p["period_us"]),
            ("worker_consumption_age_ns", row["fresh"] + row["worker_late"],
             row["worker_late"], p["freshness_us"])):
        series = row[name]
        values = [natural(series, k) for k in ("p50", "p99", "p999", "max")]
        require(natural(series, "count") == count and sorted(values) == values
                and (values[-1] >= deadline*1000) == bool(late)
                and (count > 0 or values[-1] == 0), "inconsistent " + name)
    # Original series have no mid-period wake. Preserve their exact summary
    # format and reject a mixed receipt that silently drops this option.
    detail = CHECKPOINT + ("collect_us", "max_collect_ns", "producer_cpu_ns", "release_delay_ns")
    if "collect_us" not in p:
        require(not any(k in row for k in detail), "unexpected checkpoint fields")
        return
    checks, missed, taken, fresh, over = (natural(row, k) for k in CHECKPOINT)
    work = natural(row, "max_collect_ns")
    require(natural(row, "collect_us") == p["collect_us"] and
            over <= checks and taken <= min(row["returned"], checks*p["slots"]) and
            fresh <= min(row["fresh"], taken) and taken-fresh <= row["returned"]-row["fresh"] and
            (checks or work == 0), "bad checkpoint counters")
    require((row["accepted"] <= checks+missed <= n-row["skipped"]) if p["collect_us"]
            else checks+missed == 0, "bad number of collection wakes")
    # The first possible take of a newly submitted ticket is either a
    # checkpoint or a later absolute release, even after skipped periods.
    earliest = p["collect_us"] or p["period_us"]
    age = row["worker_consumption_age_ns"]
    require((not age["count"] or age["p50"] >= earliest*1000) and
            (p["freshness_us"] > p["period_us"] or fresh == row["fresh"]) and
            (p["freshness_us"] > earliest or not row["fresh"]),
            "results predate the first possible collection")
    require(natural(row, "producer_cpu_ns") > 0, "missing producer CPU time")
    delay = row["release_delay_ns"]
    values = [natural(delay, k) for k in ("p50", "p99", "p999", "max")]
    require(natural(delay, "count") == n-row["skipped"] and sorted(values) == values
            and values[-1] < 1000*p["period_us"]
            and all(delay[k] <= row["cpu_completion_ns"][k] for k in ("p50","p99","p999","max")),
            "inconsistent release delay")


def summarize(blocks, p):
    result = []
    for count in p["counts"]:
        rows = [row for b in blocks if len(b["cpus"]) == count for row in b["workers"]]
        result.append(dict(producers=count, **{k: sum(r[k] for r in rows) for k in COUNT},
                           max_cpu_ns=max(r["cpu_completion_ns"]["max"] for r in rows),
                           max_age_ns=max(r["worker_consumption_age_ns"]["max"] for r in rows)))
        if "collect_us" in p:
            result[-1].update({k: sum(r[k] for r in rows) for k in CHECKPOINT + ("producer_cpu_ns",)})
            result[-1].update(max_collect_ns=max(r["max_collect_ns"] for r in rows),
                              max_release_delay_ns=max(r["release_delay_ns"]["max"] for r in rows))
    return result


def placement(doc):
    report = doc["host_placement"]
    p = doc["protocol"]
    require(p["target"] == "vm" and report["status"] == "passed" and report["phase"] == "after"
            and report["command_exit"] == 0 and doc["nonce"] == report["nonce"]
            and re.fullmatch("[0-9a-f]{32}", doc["nonce"]), "invalid VM guard")
    guest = dict(doc, host_placement=None)
    require(fingerprint(guest) == report["guest_fingerprint"], "wrong guest capture")
    before = report["initial"]["vcpus"]
    require(before and len(before) > max(p["cpus"] + [p["worker_cpu"]])
            and not rt_vm.conflicts(before), "missing or shared physical CPUs")
    for row in before:
        require(row["allowed"][0] in row["siblings"] and natural(row, "tid") > 0
                and natural(row, "start") > 0, "incomplete physical topology")
    elapsed = doc["blocks"][-1]["end_mono_ns"] - doc["blocks"][0]["origin_mono_ns"]
    checks = natural(report, "checks")
    gap = natural(report, "max_interval_ns")
    require(checks >= 3 and natural(report, "during") == checks-2
            and 0 < gap <= 500000000 and elapsed <= natural(report, "duration_ns") <= gap*(checks-1),
            "incomplete VM sampling interval")


def validate(doc, *, strict=False, require_vm=False, require_cuda=False, require_joint=False, long_run=False):
    require(doc["schema"] == SCHEMA and doc["fingerprint"] == fingerprint(doc), "invalid report digest")
    p = doc["protocol"]
    planned = plan(p)
    hw = doc["hardware"]
    require(hw["kernel"] and hw["arch"] and set(p["cpus"]+[p["worker_cpu"]]) <= set(hw["allowed"])
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in (hw["boot"], doc["bench_sha256"])),
            "missing hardware identity")
    require(len(doc["blocks"]) == len(planned), "missing blocks")
    previous = 0
    for block, chosen in zip(doc["blocks"], planned):
        start = natural(block, "origin_mono_ns")
        rows = block["workers"]
        require(block["cpus"] == chosen and len(chosen) == len(rows) and start > previous,
                "inconsistent order, count or time")
        for cpu, row in zip(chosen, rows):
            verify_worker(row, cpu, start, p)
        previous = max(row["end_mono_ns"] for row in rows)
        require(previous == block["end_mono_ns"], "incorrect block duration")
    require(doc["summary"] == summarize(doc["blocks"], p), "wrong summary")
    if doc["host_placement"] is not None:
        placement(doc)
    if require_vm or (strict and p["target"] == "vm"):
        require(doc["host_placement"] is not None, "VM placement unverified")
    if require_cuda:
        require(p["device"] >= 0, "simulation cannot verify CUDA")
    if require_joint:
        require(p["required"], "worker output was optional during this measurement")
    if long_run:
        require(strict and p["period_us"] == 1000 and p["iterations"] == 1800000,
                "need a strict 30-minute 1 kHz series")
    if strict:
        require(p["rt"] and p["target"] != "unknown", "strict verification requires an identified RT target")
        if p["target"] == "bare-metal":
            require(hw.get("hypervisor_visible") is False, "bare-metal target unverified")
            used = set()
            for cpu in p["cpus"]+[p["worker_cpu"]]:
                siblings = hw["siblings"][str(cpu)]
                require(cpu in siblings and not used.intersection(siblings), "physical cores not distinct")
                used.update(siblings)
        for row in doc["summary"]:
            require(not any(row[k] for k in ("required_misses", "producer_cpp_allocations", "stale",
                                             "producer_minor_faults", "producer_major_faults")),
                    "strict deadline, correctness, fault or allocation check failed")


def measure(bench, chosen, p):
    jobs = []
    start = time.monotonic_ns() + p["lead_ms"]*1000000
    end = start + p["period_us"]*p["iterations"]*1000 + 45000000000
    rows = []
    try:
        for cpu in chosen:
            cmd = [str(bench), "--cpu", str(cpu), "--origin-ns", str(start)]
            for key in ("iterations", "period_us", "guard_us", "freshness_us", "slots",
                        "sim_delay_us", "worker_cpu", "collect_us"):
                cmd += ["--"+key.replace("_", "-"), str(p[key])]
            if p["device"] >= 0:
                cmd += ["--cuda", str(p["device"])]
            if p["required"]:
                cmd += ["--required"]
            if p["rt"]:
                cmd += ["--fifo", "50", "--lock", "--require-rt"]
            jobs.append(subprocess.Popen(cmd, env={**os.environ, **THREAD_ENV}, text=True,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        for cpu, job in zip(chosen, jobs):
            out, err = job.communicate(timeout=max(0.1, (end-time.monotonic_ns())/1e9))
            require(job.returncode in (0, 1) and out, f"CPU {cpu} failed ({job.returncode}) {err.strip()}")
            row = json.loads(out)
            verify_worker(row, cpu, start, p)
            rows.append(row)
    finally:
        for job in jobs:
            if job.poll() is None:
                job.kill()
            job.wait()
    return dict(cpus=chosen, workers=rows, origin_mono_ns=start,
                end_mono_ns=max(r["end_mono_ns"] for r in rows))


def save(doc, output):
    if output == "-":
        print(json.dumps(doc))
    else:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        print(json.dumps(doc["summary"]))


def run(args):
    bench = args.bench.resolve(strict=True)
    p = {k: getattr(args, k) for k in ("cpus", "worker_cpu", "target", "load", "rt", "required",
            "slots", "period_us", "guard_us", "freshness_us", "sim_delay_us", "rounds", "iterations",
            "collect_us")}
    p.update(device=args.cuda, thread_env=THREAD_ENV, counts=args.counts or list(range(1, len(args.cpus)+1)),
             lead_ms=args.lead_ms if args.lead_ms is not None else (5000 if args.cuda >= 0 else 500))
    planned = plan(p)
    allowed = sorted(os.sched_getaffinity(0))
    cpus = args.cpus + [args.worker_cpu]
    require(set(cpus) <= set(allowed), "CPU outside affinity")
    siblings = {}
    for cpu in cpus:
        label = optional(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        siblings[str(cpu)] = sorted(parse_cpus(label)) if label else []
    hardware = dict(kernel=platform.release(), arch=platform.machine(), allowed=allowed, siblings=siblings,
                    hypervisor_visible=hypervisor_visible(), os_release=optional("/etc/os-release"),
                    boot=digest(Path("/proc/sys/kernel/random/boot_id")))
    doc = dict(schema=SCHEMA, protocol=p, hardware=hardware, nonce=args.nonce, host_placement=None,
               started_utc=utc(), blocks=[], bench_sha256=digest(bench))
    if args.output != "-":
        require(not Path(args.output).exists() and not Path(args.output+".partial").exists(),
                "refusing to replace an existing report")
    for chosen in planned:
        block = measure(bench, chosen, p)
        doc["blocks"].append(block)
        if args.output != "-":
            path = Path(args.output+".partial")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x" if len(doc["blocks"]) == 1 else "a") as f:
                if len(doc["blocks"]) == 1:
                    print(json.dumps(dict(doc, blocks=[])), file=f)
                print(json.dumps(block), file=f)
    require(digest(bench) == doc["bench_sha256"], "benchmark changed")
    doc.update(summary=summarize(doc["blocks"], p), finished_utc=utc())
    result = signed(doc)
    validate(result)
    save(result, args.output)
    if args.output != "-":
        Path(args.output+".partial").unlink()
    if args.strict:
        validate(result, strict=True)


def guard(args):
    require(1 <= args.vcpus <= 65536 and args.pid > 0 and args.guest[:1] == ["--"] and
            any("{nonce}" in item for item in args.guest[1:]), "guest command must include {nonce}")
    require(args.output != "-" and not Path(args.output).exists(), "choose a new file")
    nonce = secrets.token_hex(16)
    command = [item.replace("{nonce}", nonce) for item in args.guest[1:]]
    samples = []

    def observe():
        current = rt_vm.snapshot(args.pid, args.vcpus)
        samples.append(time.monotonic_ns())
        return current

    with tempfile.TemporaryFile(mode="w+") as output:
        report = rt_vm.guard(observe, command, stdout=output)
        require(report["status"] == "passed" and len(samples) >= 3, json.dumps(report))
        output.seek(0)
        guest = json.load(output)
    validate(guest)
    require(guest["nonce"] == nonce and guest["host_placement"] is None, "unexpected guest receipt")
    report.update(duration_ns=samples[-1]-samples[0], during=len(samples)-2, nonce=nonce,
                  max_interval_ns=max(b-a for a,b in zip(samples, samples[1:])),
                  guest_fingerprint=guest["fingerprint"])
    result = signed(dict(guest, host_placement=report))
    validate(result, require_vm=True)
    save(result, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    capture = modes.add_parser("run")
    capture.add_argument("--bench", required=True, type=Path)
    capture.add_argument("--cpus", required=True, type=lambda s: list(map(int, s.split(","))))
    capture.add_argument("--counts", type=lambda s: list(map(int, s.split(","))))
    capture.add_argument("--worker-cpu", type=int, required=True)
    capture.add_argument("--output", required=True)
    capture.add_argument("--nonce")
    capture.add_argument("--cuda", type=accelerator, default=-1)
    capture.add_argument("--collect-us", type=int, default=0,
                         help="one additional absolute wake after each release to take completed slots")
    capture.add_argument("--target", choices=("unknown","vm","bare-metal"), default="unknown")
    capture.add_argument("--load", choices=("none","memory","network","cuda","mixed"), default="none",
                         help="label externally generated load")
    for key, value in (("period-us", 1000), ("guard-us", 100), ("freshness-us", 2000),
                       ("slots", 2), ("iterations", 10000), ("rounds", 1), ("sim-delay-us", 0),
                       ("lead-ms", None)):
        capture.add_argument("--"+key, type=int, default=value)
    for key in ("rt", "required", "strict"):
        capture.add_argument("--"+key, action="store_true")
    host = modes.add_parser("guard")
    host.add_argument("--pid", required=True, type=int, help="guest QEMU PID on this host")
    host.add_argument("--vcpus", required=True, type=int)
    host.add_argument("--output", required=True)
    host.add_argument("guest", nargs=argparse.REMAINDER)
    check = modes.add_parser("check")
    check.add_argument("path", type=Path)
    for name in ("strict", "require-vm", "require-cuda", "require-joint", "long-run"):
        check.add_argument("--"+name, action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "guard":
        guard(args)
    else:
        doc = json.loads(args.path.read_text())
        validate(doc, strict=args.strict, require_vm=args.require_vm, require_cuda=args.require_cuda,
                 require_joint=args.require_joint, long_run=args.long_run)
        print(json.dumps(dict(verified=True, strict=args.strict, host_placement=bool(doc["host_placement"]),
                              backend="simulation" if doc["protocol"]["device"] < 0 else "cuda",
                              required=doc["protocol"]["required"], summary=doc["summary"])))


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, AttributeError) as exc:
        sys.exit(f"rt_followup: {exc}")
