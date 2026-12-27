#!/usr/bin/env python3
"""Measure inline AXON GEMV or GEMM streams on PREEMPT_RT and verify saved profiles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone


SCHEMA = "axon.rt-scaling.v1"
PERIOD = 1_000_000
WORKLOAD = "inline-gemv-f32-256x256-1khz"
THREAD_ENV = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  MALLOC_ARENA_MAX="2")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule(cpus, counts, rounds):
    require(cpus and all(type(c) is int and 0 <= c < 65536 for c in cpus)
            and len(set(cpus)) == len(cpus), "expected distinct CPUs")
    require(counts and all(type(c) is int and 1 <= c <= len(cpus) for c in counts)
            and sorted(set(counts)) == counts, "worker counts must be increasing and in range")
    require(type(rounds) is int and 1 <= rounds <= 1000, "invalid round count")
    plan = []
    for i in range(rounds):
        pos = i % len(cpus)
        order = cpus[pos:] + cpus[:pos]
        plan.extend(order[:count] for count in (counts if i % 2 == 0 else reversed(counts)))
    return plan


def natural(row, key):
    v = row.get(key)
    require(type(v) is int and v >= 0, f"invalid {key}")
    return v


def workload_id(side, precision, period):
    if side is None:
        require(precision == 32 and period == PERIOD, "GEMV requires FP32 and 1 ms")
        return WORKLOAD
    require(type(side) is int and side in (16, 32, 64) and type(precision) is int and precision in (32, 64),
            "unsupported GEMM shape or precision")
    require(type(period) is int and 1000 <= period <= 1_000_000_000 and period % 1000 == 0,
            "invalid GEMM period")
    return f"inline-gemm-f{precision}-{side}x{side}-{period // 1000}us"


def validate_worker(row, cpu, origin, iterations, guard_us, fifo, protocol=None):
    protocol = protocol or {}
    period = protocol.get("period_ns", PERIOD)
    side = protocol.get("gemm")
    if side is not None:
        require(row.get("operation") == "gemm" and row.get("provider") == "axon"
                and natural(row, "size") == side and natural(row, "precision") == protocol["precision"]
                and isinstance(row.get("kernel"), str) and row["kernel"], "wrong GEMM operation")
        natural(row, "cpp_allocations")
    else:
        # Historical rows omit the operation fields.
        require(row.get("operation", "gemv") == "gemv" and row.get("size", 256) == 256
                and row.get("precision", 32) == 32, "wrong GEMV operation")
    expected = dict(cpu=cpu, pinned_cpu=cpu, origin_mono_ns=origin, iterations=iterations,
                    period_ns=period, guard_us=guard_us, fifo_priority=fifo,
                    accepted_slots=0, returned_slots=0, expired_before_dispatch=0)
    for name, value in expected.items():
        require(natural(row, name) == value, f"wrong {name}")
    require(row.get("dispatch") == "inline" and row.get("worker_cpu") == -1
            and row.get("rt_kernel") is True and row.get("lock_current") is True, "wrong execution mode")
    elapsed = natural(row, "measured_end_mono_ns") - origin
    require(origin > 0 and iterations > 0 and 1 <= fifo <= 99 and 0 <= guard_us * 1000 < period
            and elapsed == natural(row, "elapsed_ns") and elapsed >= (iterations - 1) * period,
            "invalid measurement interval")
    verified = natural(row, "verified")
    misses = natural(row, "deadline_misses")
    late = natural(row, "completed_late")
    require(verified > 0 and verified + natural(row, "skipped_releases") +
            natural(row, "expired_before_submission") == iterations and
            verified - late == natural(row, "on_time_verified") == iterations - misses,
            "inconsistent deadline counts")
    for k in ("process_cpu_us", "minor_faults", "major_faults"):
        natural(row, k)
    for k in ("scheduled_to_completion_ns", "service_ns"):
        stats = row.get(k)
        require(isinstance(stats, dict) and natural(stats, "count") == verified, f"wrong {k} count")
        values = [natural(stats, name) for name in ("p50", "p99", "p999", "max")]
        require(values == sorted(values), f"unordered {k}")
    completion = row["scheduled_to_completion_ns"]
    require((completion["max"] >= period) == bool(late), "late count conflicts with maximum latency")
    require(all(row["service_ns"][k] <= completion[k] for k in ("p50", "p99", "p999", "max")),
            "service time exceeds completion latency")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def optional(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def capture(build, cpus):
    def command(name, *args):
        return subprocess.check_output([str(build / name), *args], text=True, env={**os.environ, **THREAD_ENV},
                                       timeout=60)
    rt = json.loads(command("axon_rt_profile"))
    require(rt["rt_kernel"] is True, "PREEMPT_RT required")
    require(set(cpus) <= set(rt["allowed_cpus"]), "requested CPUs outside process affinity")
    info = command("axon_profile", "--inspect")
    library = re.search(r"^math_library=(.+)$", info, re.M)
    require(library and (build / "libaxon_math.so").samefile(library[1]), "unexpected math library")
    fields = dict(re.findall(r"(\w+)=([^\s]+)", info))
    model = re.search(r"^arch=\S+ model=(.*?) hypervisor_flag=", info, re.M)
    topo = {}
    for cpu in cpus:
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        topo[str(cpu)] = dict(siblings=optional(base / "topology/thread_siblings_list"),
                              governor=optional(base / "cpufreq/scaling_governor"))
    features = ("avx2", "fma", "bmi1", "bmi2", "avx512f", "neon", "sve", "sve2")
    keys = ("allowed_cpus", "cpu_quota", "sched_rt_runtime_us", "sched_rt_period_us", "memlock_bytes", "rtprio")
    try:
        os_name = platform.freedesktop_os_release().get("PRETTY_NAME")
    except (AttributeError, OSError):
        os_name = None
    hardware = dict(kernel=platform.release(), arch=platform.machine(), model=model[1] if model else None,
                    board=(optional("/proc/device-tree/model") or "").rstrip("\0") or None,
                    os=os_name,
                    hypervisor_flag=fields.get("hypervisor_flag"), topology=topo,
                    isa=[k for k in features if fields.get(k) == "1"],
                    memory_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                    cache_bytes={k: fields.get(k) for k in ("line_bytes", "l1d_bytes", "l2_bytes", "l3_bytes")},
                    **{key: rt[key] for key in keys})
    files = ("axon_periodic_bench", "axon_rt_profile", "axon_profile", "libaxon_math.so")
    binaries = dict(build_id=fields.get("build_id"), gemv_kernel=fields.get("gemv_256x256_f32"),
                    sha256={k: digest(build / k) for k in files})
    return hardware, binaries


def measure(build, cpus, protocol, lead_ms):
    processes = []
    iterations, guard, fifo = (protocol[k] for k in ("iterations", "guard_us", "fifo"))
    start = time.monotonic_ns() + lead_ms * 1_000_000
    deadline = start + iterations * protocol["period_ns"] + 10_000_000_000
    rows = []
    try:
        for cpu in cpus:
            cmd = [str(build / "axon_periodic_bench"), "--cpu", str(cpu), "--origin-ns", str(start),
                   "--iterations", str(iterations), "--guard-us", str(guard), "--fifo", str(fifo),
                   "--lock", "--require-rt"]
            if "gemm" in protocol:
                cmd.extend(["--gemm", str(protocol["gemm"]), "--precision", str(protocol["precision"]),
                            "--period-us", str(protocol["period_ns"] // 1000)])
            processes.append(subprocess.Popen(cmd, env={**os.environ, **THREAD_ENV}, text=True,
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        for cpu, proc in zip(cpus, processes):
            out, err = proc.communicate(timeout=max(0.1, (deadline - time.monotonic_ns()) / 1e9))
            require(proc.returncode == 0, f"worker CPU {cpu} failed ({proc.returncode}): {err.strip()}")
            row = json.loads(out)
            validate_worker(row, cpu, start, iterations, guard, fifo, protocol)
            rows.append(row)
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return dict(cpus=cpus, origin_mono_ns=start, workers=rows)


def summarize(blocks, counts):
    results = []
    for n in counts:
        group = [b for b in blocks if len(b["cpus"]) == n]
        rows = [row for b in group for row in b["workers"]]
        def total(key):
            return sum(row[key] for row in rows)
        scheduled = total("iterations")
        latency = [row["scheduled_to_completion_ns"] for row in rows]
        results.append(dict(workers=n, scheduled=scheduled, on_time=total("on_time_verified"),
                            deadline_misses=total("deadline_misses"), skipped=total("skipped_releases"),
                            expired=total("expired_before_submission"), late=total("completed_late"),
                            worst_worker_p999_ns=max(t["p999"] for t in latency),
                            max_completion_ns=max(t["max"] for t in latency),
                            process_cpu_us=total("process_cpu_us"), minor_faults=total("minor_faults"),
                            major_faults=total("major_faults")))
    return results


def run(args):
    build = args.build.resolve(strict=True)
    cpus = args.cpus
    counts = args.counts or list(range(1, len(cpus) + 1))
    rounds = args.rounds if args.rounds is not None else len(cpus)
    period = args.period_us * 1000
    workload = workload_id(args.gemm, args.precision, period)
    protocol = dict(workload=workload, cpus=cpus, counts=counts, rounds=rounds, iterations=args.iterations,
                    fifo=args.fifo, guard_us=args.guard_us, period_ns=period, lead_ms=args.lead_ms,
                    external_load="none_injected", thread_env=THREAD_ENV)
    if args.gemm is not None:
        protocol.update(gemm=args.gemm, precision=args.precision)
    if args.strict:
        protocol["strict"] = True
    plan = schedule(cpus, counts, rounds)
    check_options(protocol)
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", args.target), "invalid target name")
    hardware, binaries = capture(build, cpus)
    if args.gemm is not None:
        # The inspect probe describes the historical GEMV shape. GEMM rows
        # carry the actual kernel selected by the corresponding worker.
        binaries.pop("gemv_kernel", None)
    artifact = dict(schema=SCHEMA, target=args.target, started_utc=utc(), protocol=protocol,
                    hardware=hardware, binaries=binaries, host_placement=None, blocks=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    require(not args.output.exists(), "refusing to replace an existing profile")
    with partial.open("x") as log:
        print(json.dumps(artifact), file=log, flush=True)
        for i, selected in enumerate(plan, 1):
            block = measure(build, selected, protocol, args.lead_ms)
            artifact["blocks"].append(block)
            print(json.dumps(block), file=log, flush=True)
            print(f"{i}/{len(plan)} CPUs {selected} missed {sum(r['deadline_misses'] for r in block['workers'])}",
                  file=sys.stderr, flush=True)
    artifact["finished_utc"] = utc()
    require(all(digest(build / name) == expected for name, expected in binaries["sha256"].items()),
            "binary changed while measuring")
    artifact["summary"] = summarize(artifact["blocks"], counts)
    validate(artifact)
    with args.output.open("x") as f:
        json.dump(artifact, f, indent=2)
        f.write("\n")
    partial.unlink()


def check_options(protocol):
    period = natural(protocol, "period_ns")
    require(protocol["workload"] == workload_id(protocol.get("gemm"), protocol.get("precision", 32), period)
            and type(protocol.get("strict", False)) is bool, "incompatible workload")
    if "gemm" in protocol:
        require(protocol["gemm"] is not None and "precision" in protocol, "incomplete GEMM protocol")
    for field, low, high in (("iterations", 1, 1800000), ("fifo", 1, 99),
                             ("guard_us", 0, period // 1000 - 1), ("lead_ms", 100, 5000)):
        require(low <= natural(protocol, field) <= high, f"invalid {field}")


def validate(profile, *, require_placement=False):
    require(profile["schema"] == SCHEMA and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", profile["target"]),
            "unknown profile or target")
    protocol = profile["protocol"]
    check_options(protocol)
    cpus, counts, rounds = (protocol[k] for k in ("cpus", "counts", "rounds"))
    require(protocol["external_load"] == "none_injected" and protocol["thread_env"] == THREAD_ENV,
            "incompatible workload")
    hardware = profile["hardware"]
    require(hardware["kernel"] and hardware["arch"] and set(cpus) <= set(hardware["allowed_cpus"]),
            "inconsistent hardware")
    for name in ("axon_periodic_bench", "axon_profile", "axon_rt_profile", "libaxon_math.so"):
        require(re.fullmatch("[0-9a-f]{64}", profile["binaries"]["sha256"][name]), "invalid digest")
    plan = schedule(cpus, counts, rounds)
    blocks = profile["blocks"]
    require(len(plan) == len(blocks), "incomplete series")
    previous = 0
    for selected, block in zip(plan, blocks):
        start, rows = block["origin_mono_ns"], block["workers"]
        require(selected == block["cpus"] and len(rows) == len(selected) and start > previous,
                "wrong CPU assignment, missing workers or overlapping trials")
        for cpu, row in zip(selected, rows):
            validate_worker(row, cpu, start, protocol["iterations"], protocol["guard_us"], protocol["fifo"],
                            protocol)
            # Apply qualification only after recording the complete sweep to
            # the partial log so that a missed deadline preserves its evidence.
            if protocol.get("strict"):
                require(not (row["deadline_misses"] or row["minor_faults"] or row["major_faults"]
                             or natural(row, "cpp_allocations")), "strict periodic checks failed")
        previous = max(row["measured_end_mono_ns"] for row in rows)
    require(profile["summary"] == summarize(blocks, counts), "summary mismatch")
    begin, end = (datetime.fromisoformat(profile[k]) for k in ("started_utc", "finished_utc"))
    require(begin.tzinfo == end.tzinfo == timezone.utc and end > begin, "invalid UTC timestamps")
    proof = profile["host_placement"]
    if require_placement:
        require(proof is not None and natural(proof, "checks") >= 3
                and natural(proof, "max_interval_ns") <= 500_000_000,
                "VM qualification needs placement checks before, during and after at most 500 ms apart")
    if proof is not None:
        require(proof["status"] == "passed" and proof["restored"] is True and proof["drift"] is False
                and proof["before"] == proof["after"] and len(proof["before"]) == proof["vcpus"]
                and max(cpus) < proof["vcpus"] and len(proof["smt"]) == proof["vcpus"]
                and proof["checks"] >= 2 and proof["duration_ns"] >= previous - blocks[0]["origin_mono_ns"]
                and 0 < proof["max_interval_ns"] <= proof["duration_ns"]
                and proof["max_interval_ns"] * (proof["checks"] - 1) >= proof["duration_ns"],
                "invalid host placement record")
        used = set()
        for cpu, group in zip(proof["before"], proof["smt"]):
            require(cpu in group and not used.intersection(group), "overlapping physical cores")
            used.update(group)


def catalog(root):
    lines = ["# AXON 실시간 코어 확장 시험", "",
             "[측정 방법과 해석](README.ko.md) · `tools/rt_scaling.py index`로 생성", "",
             "호스트 배치 미검증은 물리 코어 분리를 확인하지 못했다는 뜻이다. "
             "p99.9는 완료한 연산에 대해 작업자·구간별로 계산한 값 중 최댓값이다. "
             "CPU 사용률은 모든 작업자의 합계이며 논리 CPU 하나가 100%다.", "",
             "| 장비와 원본 | UTC | 호스트 배치 | FIFO | 조기 기상 µs | 작업자 | 예정 | 누락 | p99.9 µs | 최대 µs | CPU % |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    paths = sorted(root.glob("*/*.json"))
    require(paths, "no profiles found")
    seen = set()
    for path in paths:
        profile = json.loads(path.read_text())
        validate(profile)
        target = profile["target"]
        stamp = profile["started_utc"]
        require(path.parent.name == target and re.fullmatch(r"[a-zA-Z0-9_-]+[.]json", path.name),
                f"unexpected profile path {path}")
        require((target, stamp) not in seen, f"duplicate recording {path}")
        seen.add((target, stamp))
        protocol = profile["protocol"]
        placement = "검사 기록 있음" if profile["host_placement"] else "미검증"
        window_us = protocol["iterations"] * protocol["rounds"] * protocol["period_ns"] / 1000
        label = target if protocol["workload"] == WORKLOAD else f"{target} · {protocol['workload']}"
        for row in profile["summary"]:
            lines.append(f"| [{label}]({target}/{path.name}) | {stamp[:19]} | {placement} "
                         f"| {protocol['fifo']} | {protocol['guard_us']} | {row['workers']} "
                         f"| {row['scheduled']:,} | {row['deadline_misses']:,} "
                         f"| {row['worst_worker_p999_ns']/1000:.3f} | {row['max_completion_ns']/1000:.3f} "
                         f"| {100 * row['process_cpu_us']/window_us:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("run")
    collect.add_argument("build", type=Path)
    collect.add_argument("output", type=Path)
    collect.add_argument("--target", required=True, help="portable hardware label, e.g. pi5-debian-rt")
    collect.add_argument("--cpus", type=lambda s: list(map(int, s.split(","))), required=True)
    collect.add_argument("--counts", type=lambda s: list(map(int, s.split(","))))
    collect.add_argument("--rounds", type=int)
    collect.add_argument("--iterations", type=int, default=10000)
    collect.add_argument("--gemm", type=int, choices=(16, 32, 64), help="square GEMM instead of GEMV")
    collect.add_argument("--precision", type=int, choices=(32, 64), default=32)
    collect.add_argument("--period-us", type=int, default=1000)
    collect.add_argument("--strict", action="store_true",
                         help="require zero misses, page faults and C++ allocations after warmup")
    collect.add_argument("--guard-us", type=int, default=100)
    collect.add_argument("--fifo", type=int, default=50)
    collect.add_argument("--lead-ms", type=int, default=1000)
    check = commands.add_parser("check")
    check.add_argument("profiles", type=Path, nargs="+")
    check.add_argument("--require-placement", action="store_true",
                       help="reject measurements without physical vCPU/SMT placement evidence")
    index = commands.add_parser("index")
    index.add_argument("directory", type=Path)
    index.add_argument("--check", action="store_true", help="compare INDEX.md without writing")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "index":
        output = args.directory / "INDEX.md"
        table = catalog(args.directory)
        if args.check:
            require(output.read_text() == table, f"stale index {output}")
        else:
            output.write_text(table)
    else:
        for path in args.profiles:
            data = json.loads(path.read_text())
            validate(data, require_placement=args.require_placement)
            print(path, data["target"], len(data["blocks"]), "blocks",
                  sum(r["deadline_misses"] for r in data["summary"]), "misses")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, AttributeError) as exc:
        sys.exit(f"rt_scaling: {exc}")
