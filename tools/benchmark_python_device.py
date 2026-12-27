#!/usr/bin/env python3
"""Compare synchronous Python matrix plans on CPU, CUDA and tuned host input.

Requires the CUDA extension and its matching libaxon_runtime_c.so. Selected
CPU, ordinary host CUDA and automatic plans use the extension. The C ABI
control uses pageable buffers too, so comparisons against pinned host and
device-resident arrays can use the same ctypes binding. Different bindings
include different Python overhead. Preparation is in the listed order,
including lazy initialization; these are not isolated cold-start timings.

Setup includes the initial copy into pinned/device buffers. Time to first
host result also includes the first execution and any explicit readback.
Steady execution assumes data already in the stated location. Each round
uses separate throughput and per-call timing passes in randomized path order.
Checks and additional readbacks are untimed. The array plan byte counters
cover exactly 1 + 2*rounds*iterations executions, excluding initial placement
and separate verification reads. --quick is a functionality check only.
"""
import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter_ns

from benchmark_python import fingerprint, get_boot_token, get_environment
from benchmark_python_workloads import percentiles, require, timed, validate_environment

SCHEMA = "axon.python-device.v1"
PATHS = ("cpu", "cuda_pageable", "auto", "ctypes_pageable", "ctypes_pinned", "ctypes_resident")
TRAFFIC = ("h2d_bytes", "d2h_bytes", "d2d_bytes", "host_copy_bytes", "mapped_bytes")
GPU_KEYS = ("name", "driver_api", "build_api", "major", "minor", "total_sms", "device")
P, I, U, N = ct.c_void_p, ct.c_int32, ct.c_uint32, ct.c_uint64


# Public C layouts from include/axon/abi/{array,numeric}.h.
class Config(ct.Structure):
    _fields_ = [("size", U), ("abi", U), ("device", I), ("copy_never", U), ("sms", U),
                ("pinned_bytes", N), ("device_bytes", N), ("chunk_bytes", N)]


class Descriptor(ct.Structure):
    _fields_ = [("data", P), ("bytes", N), ("rows", N), ("cols", N), ("stride", N),
                ("precision", U), ("complex_data", U), ("device", I), ("writable", U)]


class Operation(ct.Structure):
    _fields_ = ([(k, U) for k in ("size", "abi", "op", "precision", "provider", "kernel", "inplace",
                                    "axon_only", "vendor_threads", "slots")] +
                [(k, N) for k in ("m", "n", "k", "lda", "ldb")] +
                [("twiddles", P), ("twiddle_count", N)])


def load_abi(axon):
    path = Path(axon.__file__).resolve().with_name("libaxon_runtime_c.so")
    lib = ct.CDLL(str(path))

    def bind(suffix, result, *arguments):
        func = getattr(lib, "axon_" + suffix)
        func.restype, func.argtypes = result, list(arguments)

    bind("runtime_math_build_id", ct.c_char_p)
    bind("runtime_create_numeric", I, P, ct.POINTER(P))
    bind("runtime_destroy", None, P)
    bind("arrays_create", P, P, ct.POINTER(Config))
    bind("arrays_destroy", None, P)
    bind("arrays_diagnostics", ct.c_char_p, P)
    bind("array_error", ct.c_char_p)
    bind("array_borrow", P, P, ct.POINTER(Descriptor))
    bind("array_empty", P, P, ct.POINTER(Descriptor), U)
    bind("array_destroy", None, P)
    bind("array_copy", I, P, P, P)
    bind("array_prepare", P, P, ct.POINTER(Operation), P, P, P, U)
    bind("array_execute", I, P, P, P, P)
    bind("array_diagnostics", ct.c_char_p, P)
    bind("array_plan_destroy", None, P)
    require(lib.axon_runtime_math_build_id().decode() == axon.math_build_id, "runtime math build mismatch")
    return lib, hashlib.sha256(path.read_bytes()).hexdigest()


class ABIPlan:
    """Own C handles in reverse construction order. Keep NumPy storage live."""

    def __init__(self, owner, lib, name, a, b, out):
        self.lib = lib
        self.host = a, b, out
        runtime = P()
        require(lib.axon_runtime_create_numeric(None, ct.byref(runtime)) == 0, "runtime creation failed")
        owner.callback(lib.axon_runtime_destroy, runtime)
        cfg = Config(ct.sizeof(Config), 1, 0, 0, 0, 2**64-1, 2**64-1, 0)
        ctx = self.ctx = self.checked(lib.axon_arrays_create(runtime, ct.byref(cfg)))
        owner.callback(lib.axon_arrays_destroy, ctx)
        pinned = name == "ctypes_pinned"
        precision = a.itemsize * 8
        buffers = []
        for index, host in enumerate(self.host):
            desc = Descriptor(host.ctypes.data, host.nbytes, *host.shape, host.shape[1],
                              precision, 0, -1, index == 2)
            src = self.checked(lib.axon_array_borrow(ctx, ct.byref(desc)))
            owner.callback(lib.axon_array_destroy, src)
            if index == 2:
                self.host_out = src
            if name != "ctypes_pageable":
                desc.device = -1 if pinned else 0
                dst = self.checked(lib.axon_array_empty(ctx, ct.byref(desc), pinned))
                owner.callback(lib.axon_array_destroy, dst)
                if index != 2:
                    self.copy(src, dst)
                src = dst
            buffers.append(src)
        self.buffers = tuple(buffers)
        op = Operation(ct.sizeof(Operation), 1, 1, precision, vendor_threads=1, slots=1,
                       m=a.shape[0], n=b.shape[1], k=a.shape[1])
        self.plan = self.checked(lib.axon_array_prepare(ctx, ct.byref(op), *buffers, 0))
        owner.callback(lib.axon_array_plan_destroy, self.plan)

    def checked(self, value):
        if not value:
            raise RuntimeError((self.lib.axon_array_error() or b"AXON array API failed").decode())
        return value

    def copy(self, src, dst):
        self.checked(self.lib.axon_array_copy(self.ctx, src, dst) == 0)

    def execute(self):
        if self.lib.axon_array_execute(self.plan, *self.buffers):
            self.checked(False)

    def readback(self):
        self.copy(self.buffers[-1], self.host_out)

    def diagnostics(self):
        return self.checked(self.lib.axon_array_diagnostics(self.plan))

    def context(self):
        return json.loads(self.checked(self.lib.axon_arrays_diagnostics(self.ctx)))


def traffic(shape, item, count, device, name):
    m, k, n = shape
    moved = device == "cuda" and name != "ctypes_resident"
    inputs = count * item * k*(m+n) if moved else 0
    output = count * item * m*n if moved else 0
    return dict(h2d_bytes=inputs, d2h_bytes=output, d2d_bytes=0, mapped_bytes=0,
                host_copy_bytes=0 if name == "ctypes_pinned" else inputs + output)


def details(plan, name):
    raw = json.loads(plan.diagnostics())
    if name.startswith("ctypes_"):
        device = "cuda" if raw["device"] == 0 else "cpu"
        kernel = provider = raw["provider"]
    else:
        device, kernel, provider = plan.device, plan.kernel, plan.provider
    # Numeric diagnostics can include local provider paths. Keep only the
    # selection and observed byte counts needed to check the comparison.
    row = dict(binding="ctypes" if name.startswith("ctypes_") else "extension",
               device=device, provider=provider, kernel=kernel)
    if name != "cpu":
        require(raw["provider"] == provider and raw["device"] == (0 if device == "cuda" else -1),
                "inconsistent device diagnostics")
        row["plan"] = {k: raw[k] for k in (*TRAFFIC, "calls", "selection", "workspace_bytes",
                                         "calibration_rounds", "expected_calls", "cpu_ns", "gpu_ns",
                                         "cpu_setup_ns", "gpu_setup_ns", "cpu_first_ns", "gpu_first_ns")}
    return row


def measure(args, np, axon, owner):
    m, k, n = args.shape
    dtype = np.float32 if args.precision == 32 else np.float64
    rng = np.random.default_rng(args.seed)
    a = rng.integers(-3, 4, (m, k), dtype=np.int8).astype(dtype)
    b = rng.integers(-3, 4, (k, n), dtype=np.int8).astype(dtype)
    expected = np.einsum("ik,kj->ij", a, b, dtype=np.float64)
    lib, lib_sha = load_abi(axon)
    doc = dict(schema=SCHEMA, status="complete", conditions=get_environment(axon, np),
               benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               boot_token=get_boot_token(), runtime_c_sha256=lib_sha, quick=args.quick, shape=args.shape,
               precision=args.precision, expected_calls=args.expected_calls, seed=args.seed,
               rounds=args.rounds, iterations=args.iterations, results={})
    plans, outputs = {}, {}
    for name in PATHS:
        out = outputs[name] = np.full((m, n), np.nan, dtype=dtype)
        start = perf_counter_ns()
        if name.startswith("ctypes_"):
            plan = ABIPlan(owner, lib, name, a, b, out)
        else:
            plan = axon.prepare_matmul(a, b, out=out, device="cuda" if name == "cuda_pageable" else name,
                                       expected_calls=args.expected_calls)
        ready = perf_counter_ns()
        plan.execute()
        first = perf_counter_ns()
        if name in ("ctypes_pinned", "ctypes_resident"):
            plan.readback()
            host = perf_counter_ns()
        else:
            host = first
        np.testing.assert_array_equal(out, expected, err_msg=name)
        plans[name] = plan
        doc["results"][name] = dict(setup_ns=ready-start, first_call_ns=first-ready,
                                    first_readback_ns=host-first, setup_to_first_host_ns=host-start)
    order = list(PATHS)
    shuffle = random.Random(args.seed)
    observations = {name: [] for name in PATHS}
    for _ in range(args.rounds):
        shuffle.shuffle(order)
        for name in order:
            plan = plans[name]
            row = doc["results"][name]
            for latency in (False, True):
                outputs[name].fill(np.nan)
                start, end, cpu, samples = timed(plan.execute, args.iterations, latency, None)
                if name in ("ctypes_pinned", "ctypes_resident"):
                    plan.readback()
                np.testing.assert_array_equal(outputs[name], expected, err_msg=name)
                if latency:
                    observations[name].extend(samples)
                else:
                    row.setdefault("round_wall_cpu_ns", []).append([end-start, cpu])
    for name, row in doc["results"].items():
        plan = plans[name]
        row.update(details(plan, name))
        elapsed, cpu = map(sum, zip(*row["round_wall_cpu_ns"]))
        calls = args.iterations * args.rounds
        row.update(calls=calls, elapsed_ns=elapsed, cpu_ns=cpu, throughput_calls_s=calls*1e9/elapsed,
                   cpu_percent=100*cpu/elapsed, latency_ns=percentiles(observations[name]))
        if name.startswith("ctypes_"):
            context = plan.context()
            gpu = {k: context["cuda"][k] for k in GPU_KEYS}
            require(doc.setdefault("gpu", gpu) == gpu, "CUDA device changed")
            row["context"] = {k: context[k] for k in (*TRAFFIC, "pinned_peak_bytes", "device_peak_bytes")}
    doc["verified"] = True
    doc["fingerprint"] = fingerprint(doc)
    return doc


def validate_device(doc):
    """Require consistent timing windows, real CUDA selection and transfer counters."""
    try:
        require(doc["schema"] == SCHEMA and doc["status"] == "complete" and doc["verified"] is True,
                "missing device verification")
        require(doc["fingerprint"] == fingerprint(doc), "device fingerprint mismatch")
        validate_environment(doc)
        require(set(doc["results"]) == set(PATHS) and set(doc["gpu"]) == set(GPU_KEYS)
                and doc["gpu"]["name"] and doc["gpu"]["device"] == 0 and doc["gpu"]["driver_api"] > 0,
                "missing CUDA identity or measurement")
        require(len(doc["runtime_c_sha256"]) == 64
                and doc["conditions"]["math_build_id"] and doc["conditions"]["allowed_cpus"],
                "missing environment")
        shape = doc["shape"]
        rounds, iterations = doc["rounds"], doc["iterations"]
        require(len(shape) == 3 and doc["precision"] in (32, 64) and all(
            type(n) is int and n > 0 for n in (*shape, rounds, iterations, doc["expected_calls"])),
            "invalid run size")
        calls = rounds * iterations
        m, k, n = shape
        item = doc["precision"] // 8
        uploads = (m+n)*k*item
        readbacks = m*n*item*(1+2*rounds)
        for name, row in doc["results"].items():
            device = row["device"]
            abi = name.startswith("ctypes_")
            require(row["binding"] == ("ctypes" if abi else "extension") and row["kernel"]
                    and device in ("cpu", "cuda") and
                    (name == "auto" or device == ("cpu" if name == "cpu" else "cuda")) and
                    (row["provider"] == "cublas" if device == "cuda" else
                     row["provider"] in ("axon", "openblas", "onemkl")), f"wrong device or provider for {name}")
            samples = row["latency_ns"]["samples"]
            setup = [row[key] for key in ("setup_ns", "first_call_ns", "first_readback_ns")]
            require(all(type(ns) is int and ns >= 0 for ns in setup) and setup[0] > 0 and setup[1] > 0
                    and row["setup_to_first_host_ns"] == sum(setup), "bad startup timing")
            require(row["calls"] == len(samples) == calls and
                    all(type(x) is int and x >= 0 for x in samples) and row["latency_ns"] == percentiles(samples),
                    "bad per-call latency")
            timing = row["round_wall_cpu_ns"]
            require(len(timing) == rounds and all(type(w) is int and type(c) is int and
                    w > 0 and c >= 0 for w, c in timing), "incomplete timing")
            elapsed, cpu = map(sum, zip(*timing))
            require(row["elapsed_ns"] == elapsed and row["cpu_ns"] == cpu
                    and math.isclose(row["cpu_percent"], cpu*100/elapsed)
                    and math.isclose(row["throughput_calls_s"], calls*1e9/elapsed), "bad timing summary")
            if name == "cpu":
                continue
            plan = row["plan"]
            if name == "auto":
                require(plan["selection"] == "calibrated" and plan["calibration_rounds"] > 0
                        and plan["expected_calls"] == doc["expected_calls"] and plan["cpu_ns"] > 0
                        and plan["gpu_ns"] > 0, "missing CPU/CUDA comparison")
            else:
                require(plan["selection"] == "explicit", "expected explicit CUDA")
            expected = traffic(shape, item, 1 + 2*calls, device, name)
            require(plan["calls"] == 1 + 2*calls and all(plan[k] == expected[k] for k in TRAFFIC),
                    f"unexpected plan traffic for {name}")
            if abi:
                if name in ("ctypes_pinned", "ctypes_resident"):
                    expected["host_copy_bytes"] += uploads + readbacks
                if name == "ctypes_resident":
                    expected["h2d_bytes"], expected["d2h_bytes"] = uploads, readbacks
                context = row["context"]
                require(context["pinned_peak_bytes"] > 0 and context["device_peak_bytes"] > 0
                        and all(context[k] == expected[k] for k in TRAFFIC), f"bad context traffic for {name}")
    except (AttributeError, TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f"invalid CUDA benchmark: {exc}") from exc
    return len(PATHS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json", action="store_true")
    shapes = parser.add_mutually_exclusive_group()
    shapes.add_argument("--size", "--side", type=int, help="square matrix side (default 256, quick 32)")
    shapes.add_argument("--shape", type=int, nargs=3, metavar=("M", "K", "N"), help="(M,K) @ (K,N)")
    parser.add_argument("--precision", type=int, choices=(32, 64), default=32)
    parser.add_argument("--rounds", type=int, help="default 5, quick 1")
    parser.add_argument("--iterations", type=int, help="calls per round and pass (default 50, quick 4)")
    parser.add_argument("--expected-calls", type=int, help="auto-tuning horizon (default rounds*iterations)")
    parser.add_argument("--seed", type=int, default=51)
    args = parser.parse_args()
    if args.rounds is None:
        args.rounds = 1 if args.quick else 5
    if args.iterations is None:
        args.iterations = 4 if args.quick else 50
    if args.expected_calls is None:
        args.expected_calls = args.rounds * args.iterations
    if not args.shape:
        args.shape = [args.size if args.size is not None else (32 if args.quick else 256)] * 3
    if min(*args.shape, args.rounds, args.iterations, args.expected_calls) < 1 or args.seed < 0:
        parser.error("positive dimensions and call counts and a nonnegative seed are required")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    try:
        import numpy as np
        import axon
        with ExitStack() as owner:
            doc = measure(args, np, axon, owner)
        validate_device(doc)
    except (ImportError, OSError, TypeError, ValueError, AssertionError, RuntimeError, AttributeError) as exc:
        parser.error(f"{exc}. A CUDA build, libaxon_runtime_c.so and a visible GPU are required")
    if args.json:
        print(json.dumps(doc, indent=2, allow_nan=False))
        return
    print(f"{doc['gpu']['name']} FP{args.precision} shape {args.shape}   quick={args.quick}")
    print("Path              Device  Provider  Setup ms  First host ms  p50 us  p95 us  p99 us   CPU %")
    for name, row in doc["results"].items():
        q = row["latency_ns"]
        print(f"{name:17} {row['device']:7} {row['provider']:9} {row['setup_ns']/1e6:8.3f}"
              f" {row['setup_to_first_host_ns']/1e6:14.3f} {q['p50']/1e3:7.1f} {q['p95']/1e3:7.1f}"
              f" {q['p99']/1e3:7.1f} {row['cpu_percent']:7.1f}")


if __name__ == "__main__":
    main()
