#!/usr/bin/env python3
"""Optional Linux CUDA check. Use the CUDA-enabled AXON build directory on PYTHONPATH."""
import argparse
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from benchmark_python import fingerprint, get_boot_token, get_environment
from benchmark_python_device import ABIPlan, GPU_KEYS, P, TRAFFIC, load_abi, traffic
from benchmark_python_workloads import percentiles, require, validate_environment

SCHEMA = "axon.cuda-reference.v1"
MODES = ("resident", "pinned")
PATHS = ("axon_host_ns", "cublas_host_ns", "cublas_stream_ns")
WARMUPS = 3
SOURCE = Path(__file__).with_name("cuda_reference.cpp")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_adapter(axon, output):
    # Match the exact SDK and libraries already selected by AXON's CMake build.
    folder = Path(axon.__file__).resolve().parent
    config = (folder / "CMakeCache.txt").read_text().splitlines()
    cuda = {line.split(":")[0].removeprefix("_axon_cuda_"): line.partition("=")[2]
            for line in config if line.startswith("_axon_cuda_")}
    includes = [cuda[key] for key in ("runtime", "blas", "crt", "cccl")]
    subprocess.run(["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-Wl,-z,defs",
        "-I", SOURCE.resolve().parents[1] / "include", *["-I" + inc for inc in includes],
        SOURCE, folder / "libaxon_runtime_c.so", cuda["driver"], cuda["blas_lib"],
        "-o", output], check=True)
    fn = ct.CDLL(str(output)).measure_reference
    fn.argtypes = [P] * 6 + [ct.c_bool, ct.c_size_t, ct.c_uint, ct.c_size_t, P, P, P, P]
    fn.restype = ct.c_int
    return fn


def schedule(pairs, seed):
    require(type(pairs) is int and pairs in range(2, 10001, 2), "use 2..10000 even pairs")
    require(type(seed) is int and 0 <= seed < 2**32, "invalid seed")
    order = ["AB", "BA"] * (pairs // 2)
    random.Random(seed).shuffle(order)
    return order


def check_shape(shape):
    require(len(shape) == 3 and all(type(x) is int and 1 <= x <= 1024 for x in shape)
            and shape[2] > 1, "use M,K,N in 1..1024 with N > 1 for SGEMM")


def summary(times, order):
    require(len(times) == 3*len(order) and all(type(t) is int and t > 0 for t in times),
            "incomplete timer samples")
    a = [times[2*i + pair.index("A")] for i, pair in enumerate(order)]
    b = [times[2*i + pair.index("B")] for i, pair in enumerate(order)]
    return {**dict(zip(PATHS, map(percentiles, (a, b, times[2*len(order):])))),
            "paired_axon_over_cublas": median(x/y for x,y in zip(a,b))}


def measure(args):
    import axon
    import numpy as np

    check_shape(args.shape)
    order = schedule(args.pairs, args.seed)
    # Separate CUDA-event run avoids adding timed events to just one host path.
    modes = [0, 1]*WARMUPS + [int(c == "B") for pair in order for c in pair] + [2]*len(order)
    rng = np.random.default_rng(args.seed)
    m, k, n = args.shape
    a = rng.integers(-3, 4, (m,k), dtype=np.int8).astype("f")
    b = rng.integers(-3, 4, (k,n), dtype=np.int8).astype("f")
    expected = np.einsum("ik,kj->ij", a, b, dtype=np.float64).astype("f")
    lib, abi_hash = load_abi(axon)
    doc = dict(schema=SCHEMA, quick=args.quick, shape=args.shape, precision=32, seed=args.seed,
               order=order, pairs=args.pairs, warmups=WARMUPS, boot_token=get_boot_token(),
               benchmark_sha256=sha(Path(__file__)), adapter_sha256=sha(SOURCE),
               runtime_c_sha256=abi_hash, conditions=get_environment(axon, np), results={})
    with TemporaryDirectory() as tmp:
        native = build_adapter(axon, Path(tmp)/"reference.so")
        for mode in MODES:
            with ExitStack() as owner:
                plan = ABIPlan(owner, lib, "ctypes_"+mode, a, b, np.empty_like(expected))
                gpu = plan.context()["cuda"]
                fields = {key: gpu[key] for key in (*GPU_KEYS, "latency_polls")}
                require(doc.setdefault("gpu", fields) == fields and not gpu["chunk_bytes"]
                        and not gpu["mapped_io"] and not gpu["green"], "unsupported CUDA configuration")
                elapsed = (ct.c_uint64 * len(modes))()
                version, hits = ct.c_int(), ct.c_uint()
                workspace = json.loads(plan.diagnostics())["workspace_bytes"]
                rc = native(plan.ctx, plan.plan, *plan.buffers, expected.ctypes.data, mode == "pinned",
                            workspace, gpu["latency_polls"], len(modes), (ct.c_ubyte * len(modes))(*modes),
                            elapsed, ct.byref(version), ct.byref(hits))
                require(not rc, f"{mode} native check failed at cuda_reference.cpp line {rc}")
                require(doc.setdefault("cublas_version", version.value) == version.value, "cuBLAS changed")
                diag = json.loads(plan.diagnostics())
                after = plan.context()["cuda"]
                require(not after["poisoned"], "CUDA context failed")
                waits = {"axon_query_hits": after["latency_query_hits"] - gpu["latency_query_hits"],
                         "axon_blocking": after["latency_blocking_waits"] - gpu["latency_blocking_waits"],
                         "cublas_query_hits": hits.value,
                         "cublas_blocking": args.pairs + WARMUPS - hits.value}
                times = list(elapsed)[2*WARMUPS:]
                doc["results"][mode] = dict(verified_calls=len(modes), waits=waits,
                    times=times, **summary(times, order),
                    plan={key: diag[key] for key in (*TRAFFIC, "provider", "device", "calls", "workspace_bytes")})
    doc["fingerprint"] = fingerprint(doc)
    return doc


def validate(doc):
    require(doc["schema"] == SCHEMA and doc["fingerprint"] == fingerprint(doc), "invalid fingerprint")
    check_shape(doc["shape"])
    validate_environment(doc)
    require(doc["precision"] == 32 and doc["warmups"] == WARMUPS and doc["cublas_version"] > 0
            and doc["gpu"]["device"] == 0 and 0 <= doc["gpu"]["latency_polls"] <= 256
            and doc["gpu"]["name"] and set(doc["results"]) == set(MODES), "invalid CUDA reference")
    require(all(len(bytes.fromhex(doc[k])) == 32 for k in ("adapter_sha256", "runtime_c_sha256")),
            "missing native identity")
    pairs = doc["pairs"]
    require(not doc["quick"] or pairs == 2, "incorrect smoke run")
    require(doc["order"] == schedule(pairs, doc["seed"]), "invalid execution order")
    for mode, row in doc["results"].items():
        for path in ("axon", "cublas"):
            hits, blocked = (row["waits"][f"{path}_{k}"] for k in ("query_hits", "blocking"))
            require(type(hits) is int and type(blocked) is int and min(hits, blocked) >= 0 and
                    hits + blocked == pairs + WARMUPS and (doc["gpu"]["latency_polls"] or not hits),
                    "inconsistent completion waits")
        plan = row["plan"]
        counts = traffic(doc["shape"], 4, pairs+WARMUPS, "cuda", "ctypes_"+mode)
        require(plan["device"] == 0 and plan["provider"] == "cublas" and plan["workspace_bytes"] > 0
                and plan["calls"] == pairs+WARMUPS and row["verified_calls"] == 3*pairs+2*WARMUPS
                and all(plan[key] == value for key,value in counts.items()), "CUDA plan mismatch")
        expected = summary(row["times"], doc["order"])
        require(all(row[key] == value for key,value in expected.items()), "timing summary mismatch")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--shape", type=int, nargs=3, default=[256, 256, 256], metavar=("M","K","N"))
    cli.add_argument("--pairs", type=int, default=50)
    cli.add_argument("--seed", type=int, default=924)
    cli.add_argument("--quick", action="store_true", help="two pairs for correctness only")
    cli.add_argument("--check", type=Path)
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    if args.quick:
        args.pairs = 2
    doc = json.loads(args.check.read_bytes()) if args.check else measure(args)
    validate(doc)
    if args.json:
        print(json.dumps(doc, indent=2, allow_nan=False))
    else:
        print(doc["gpu"]["name"], "FP32", doc["shape"], "quick", doc["quick"])
        print("p50 ns       AXON host   cuBLAS host   cuBLAS stream")
        for name, row in doc["results"].items():
            print(f"{name:10}", *(f"{row[key]['p50']:12}" for key in PATHS))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"benchmark_cuda_reference: {exc}")
