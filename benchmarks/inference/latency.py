#!/usr/bin/env python3
"""Closed-loop AXON latency matrix on a synthetic packed FP32 X @ W."""
import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

import numpy as np

import compare


@dataclass(frozen=True)
class Plan:
    deadline_ns: int
    device: int = -1
    service: bool = False
    queue: int = 1
    admission_ns: int = 0
    mixed: bool = False
    background_period_ns: int = 0
    lanes: bool = False
    latency_sms: int = 0
    chunk_bytes: int = 0
    chunks_per_wait: int = 1
    latency_polls: int = -1
    bulk_polls: int = -1
    replay: bool = False
    blas_lt: bool = False
    lt_slot: int = 0
    lt_workspace_mib: int = -1

    def cli(self, name):
        result = []
        for k, v in asdict(self).items():
            flag = "--" + k.replace("_", "-")
            if k == "mixed" and v:
                result.extend([flag, "input1", name + ".bulk"])
            elif type(v) is bool:
                if v:
                    result.append(flag)
            else:
                result.extend([flag, str(v)])
        return result


def matrix(args):
    cases = {"cpu": (None, Plan(args.deadline_ns))}

    def vary(name, base, **one):
        cases[name] = base, replace(cases[base][1], **one)

    solo = "cpu"
    if args.device == "cuda":
        vary("chain", "cpu", device=0)
        vary("chain_service", "chain", service=True)
        vary("replay", "chain", replay=True)
        vary("lt", "chain", blas_lt=True)
        vary("lt_slot", "lt", lt_slot=1)
        vary("lt_zero", "lt", lt_workspace_mib=0)
        vary("lanes", "chain", lanes=True)
        solo = "lanes"
    vary("service", solo, service=True)
    vary("direct_unlimited", solo, mixed=True)
    vary("service_unlimited", "service", mixed=True)
    vary("service_bounded", "service_unlimited", background_period_ns=args.background_period_ns)
    vary("queue", "service_unlimited", queue=args.queue)
    vary("deadline", "service_unlimited", deadline_ns=args.deadline_ns // 2)
    vary("admission", "queue", admission_ns=max(1, args.deadline_ns // 3))
    if args.device == "cuda":
        vary("solo_green", "lanes", latency_sms=args.latency_sms)
        vary("service_green", "service", latency_sms=args.latency_sms)
        vary("green", "service_unlimited", latency_sms=args.latency_sms)
        vary("green_chunk", "green", chunk_bytes=args.chunk_bytes)
        vary("green_credit", "green_chunk", chunks_per_wait=args.chunks_per_wait)
        vary("chunk", "service_unlimited", chunk_bytes=args.chunk_bytes)
        vary("credit", "chunk", chunks_per_wait=args.chunks_per_wait)
        vary("latency_poll", "service_unlimited", latency_polls=64)
        vary("bulk_poll", "service_unlimited", bulk_polls=64)
    return cases


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_path(plan, d, payload):
    c, b = d["contract"], d["backend"]
    require(d["payload_sha256"] == payload and d["device"] == plan.device, "model or device mismatch")
    contract = dict(background=plan.mixed, replay=plan.replay, lanes=plan.lanes, hard_rt=False,
                    requested_latency_sms=plan.latency_sms, chunk_bytes=plan.chunk_bytes,
                    chunks_per_wait=plan.chunks_per_wait, latency_polls=plan.latency_polls,
                    bulk_polls=plan.bulk_polls, flags=4 if plan.blas_lt else 0, failed=False,
                    lt_slot=plan.lt_slot, lt_workspace_mib=plan.lt_workspace_mib)
    require(all(c[k] == v for k, v in contract.items()), "execution contract mismatch")
    if plan.device < 0:
        require(b["kind"] == "cpu", "expected CPU GEMM")
        return
    gpu, main = b["context"]["cuda"], b["plan"]
    require(gpu["device"] == main["device"] == 0 and d["parity_probes"] >= 2
            and gpu["deadline_guarantee"] is False, "unverified CUDA execution")
    require(gpu["green"] == bool(plan.latency_sms) and gpu["requested_latency_sms"] == plan.latency_sms
            and gpu["latency_sms"] >= plan.latency_sms and gpu["bulk_sms"] > 0, "SM allocation")
    if plan.latency_sms:
        require(gpu["latency_sms"] + gpu["bulk_sms"] == gpu["total_sms"], "incomplete partition")
    for k in ("latency_polls", "bulk_polls", "chunk_bytes", "chunks_per_wait"):
        if getattr(plan, k) >= 0:
            require(gpu[k] == getattr(plan, k), "CUDA setting mismatch")
    if plan.lanes:
        require(b["kind"] == "cuda_lanes" and not main["bulk"]
                and main["gemm"]["backend"] == "cublas", "lane mismatch")
        bulk = b["bulk_plan"]
        require((bulk is not None) == plan.mixed, "unexpected bulk plan")
        if plan.mixed:
            require(bulk["device"] == main["device"] and bulk["bulk"] and
                    bulk["gemm"]["backend"] == "cublas" and gpu["bulk_chunks"] > 0, "bulk lane mismatch")
    elif plan.blas_lt:
        gemm = main["gemm"]
        require(gemm["backend"] == "cublaslt", "Lt was not used")
        if plan.lt_slot:
            require(gemm["slot"] == plan.lt_slot, "Lt slot mismatch")
        if plan.lt_workspace_mib >= 0:
            require(gemm["workspace_bytes"] <= gemm["budget_bytes"] == plan.lt_workspace_mib << 20,
                    "Lt workspace mismatch")
    else:
        require(main["operator_kernels"] == ["strided_batched"]
                and main["replay_requested"] == plan.replay, "operator mismatch")
        if plan.replay:
            require(main["replay_calls"] > 0 and main["capture_failures"] == 0, "missing graph replay")
        else:
            require(main["chained_calls"] > 0 and not main["replay_calls"], "missing chain")


def check_counts(r, plan, n):
    require(r["deadline_guarantee"] is False and r["service"] == plan.service
            and r["mixed"] == plan.mixed and r["queue_depth"] == plan.queue
            and r["deadline_ns"] == plan.deadline_ns and r["admission_ns"] == plan.admission_ns
            and r["background_period_ns"] == plan.background_period_ns, "latency mode mismatch")
    require(r["offered"] == n and 0 < r["completed"] <= r["submitted"] <= n
            and n == sum(r[k] for k in ("completed", "busy", "denied", "expired", "failed"))
            and r["failed"] == r["uncertain"] == 0, "incomplete outcomes")
    require(n-r["completed"] <= r["deadline_misses"] <= n and
            math.isclose(r["miss_rate"], r["deadline_misses"]/n), "miss denominator")
    require((r["reserved_bytes"] > 0) == plan.service and
            (r["background_completed"] > 0) == plan.mixed, "missing queue or background progress")
    for k in ("delivered_ns", "decision_ns", "queue_ns", "service_ns"):
        if not plan.service and k in ("queue_ns", "service_ns"):
            require(r[k] is None, "unexpected worker timings")
        else:
            values = [r[k][p] for p in ("p50", "p95", "p99", "p999", "max")]
            require(0 <= values[0] and values == sorted(values), "invalid percentile order")


def check_output(path, reference, checksum):
    y = np.fromfile(path, np.float32)
    require(y.shape == reference.shape and np.isfinite(y).all() and
            np.allclose(y, reference, atol=compare.ATOL, rtol=compare.RTOL)
            and math.isclose(float(y.sum(dtype=np.float64)), checksum, abs_tol=1e-6),
            "eager reference or consumed checksum mismatch")
    return float(np.abs(y-reference).max())


def run(args, cases, folder):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NVIDIA_TF32_OVERRIDE="0")
    cpu = dict(env, CUDA_VISIBLE_DEVICES="")
    config = dict(shape=[args.rows, args.width], device="cpu", workload="gemm")
    for task in ("fixture", "build_axon"):
        out = subprocess.check_output([sys.executable, "-B", compare.SCRIPT, "--worker", task,
                                       json.dumps(config)], cwd=folder, env=cpu)
        if task == "fixture":
            versions = json.loads(out.splitlines()[-1])
    model = folder / "model.axir"
    payload = hashlib.sha256(model.read_bytes()[64:]).hexdigest()
    refs = [np.fromfile(folder / f"reference{i}", np.float32) for i in range(2)]
    report = dict(schema="axon.inference.latency.v1", shape=config["shape"], samples=args.samples,
                  warmup=args.warmup, sample_vram=args.sample_vram, deadline_guarantee=False,
                  binary_sha256=compare.digest(args.binary), harness_sha256=compare.digest(Path(__file__)),
                  fixture_sha256=compare.digest(compare.SCRIPT), payload_sha256=payload,
                  input_sha256=[compare.digest(folder / f"input{i}") for i in range(2)],
                  arch=platform.machine(), kernel=platform.release(), numpy=np.__version__, **versions, rows={})
    for name in args.cases or cases:
        parent, plan = cases[name]
        row = report["rows"][name] = dict(baseline=parent, plan=asdict(plan))
        command = [args.binary, model.name, "input0", name, "--payload-sha256", payload,
                   "--samples", str(args.samples), "--warmup", str(args.warmup), *plan.cli(name)]
        try:
            if args.sample_vram and plan.device >= 0:
                data, row["process_vram"] = compare.sample_process(command, folder, env)
            else:
                data = subprocess.check_output(command, cwd=folder, env=cpu if plan.device < 0 else env)
            r = row["measurement"] = json.loads(data)
            check_path(plan, r["diagnostics"], payload)
            check_counts(r, plan, args.samples)
            row["max_abs_error"] = check_output(folder / name, refs[0], r["checksum"])
            if plan.mixed:
                row["bulk_max_abs_error"] = check_output(folder / (name+".bulk"), refs[1],
                                                         r["background_checksum"])
            row["status"] = "ok"
        except (subprocess.CalledProcessError, KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.output:
                row["measurement"] = json.loads(exc.output)
            row.update(status="error", reason=str(exc) if type(exc) is ValueError else type(exc).__name__)
            print(f"{name} failed: {exc}", file=sys.stderr)
    require(compare.digest(args.binary) == report["binary_sha256"], "runner changed")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=Path("build/axon_infer_latency"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--sample-vram", action="store_true")
    cli.add_argument("--cases", nargs="+")
    for name, default in dict(samples=2000, warmup=50, rows=8, width=64, deadline_ns=100000,
                              queue=4, background_period_ns=20000, latency_sms=8,
                              chunk_bytes=512, chunks_per_wait=2).items():
        cli.add_argument("--"+name.replace("_","-"), type=int, default=default)
    args = cli.parse_args()
    if not (1 <= args.samples <= 1000000 and 0 <= args.warmup <= 100000 and 2 <= args.queue <= 256
            and 2 <= args.deadline_ns <= 10**9 and 1 <= args.background_period_ns <= 10**9
            and 1 <= args.rows <= 65536 and 2 <= args.width <= 4096 and args.rows * args.width <= 2**24):
        cli.error("invalid shape, counts or deadlines")
    if args.device == "cuda":
        if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
                            os.getenv("CUDA_VISIBLE_DEVICES", "")):
            cli.error("set CUDA_VISIBLE_DEVICES to one full idle GPU UUID")
        if not (1 <= args.latency_sms <= 65535 and 2 <= args.chunks_per_wait <= 64
                and 0 < args.chunk_bytes < args.rows * args.width * 4):
            cli.error("invalid SM request or transfer granularity")
    elif args.sample_vram:
        cli.error("--sample-vram requires CUDA")
    cases = matrix(args)
    if args.cases and (set(args.cases)-cases.keys() or len(set(args.cases)) != len(args.cases)):
        cli.error("expected distinct cases from " + ", ".join(cases))
    args.binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        report = run(args, cases, Path(tmp))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(any(row["status"] != "ok" for row in report["rows"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
