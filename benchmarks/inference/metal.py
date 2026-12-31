"""Run independent fresh-process contrasts on a trusted local benchmark fixture."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CPU_EXTRA = ("panel16", "panel32", "panel64", "blocked", "vectorized")
GPU_ATTENTION = ("batched", "batched-replay", "dense", "dense-replay", "warp", "warp-replay")
GPU_EXTRA = ("single", "single-replay", "mlp-replay", "lt-replay") + GPU_ATTENTION
NATIVE = ("axon", "fused", "replay", "session") + CPU_EXTRA + GPU_EXTRA
PYTHON = ("fixed-python", "native-python", "eager", "bridge", "graph", "ort", "compile", "build", "aoti")


def monitor(proc, deadline):
    # Observe process-local VRAM only. A busy device invalidates the entire contrast.
    nv = ct.CDLL("libnvidia-ml.so.1")
    if nv.nvmlInit_v2():
        raise RuntimeError("NVML unavailable")
    peak = 0
    try:
        device = ct.c_void_p()
        if nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"].encode(), ct.byref(device)):
            raise RuntimeError("GPU identity unknown")
        while proc.poll() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("benchmark worker did not finish")
            display = ct.c_uint()
            if nv.nvmlDeviceGetDisplayActive(device, ct.byref(display)) or display.value:
                raise RuntimeError("display attached or unknown")
            for api in (
                nv.nvmlDeviceGetComputeRunningProcesses_v3,
                nv.nvmlDeviceGetGraphicsRunningProcesses_v3,
            ):
                count, buf = ct.c_uint(1), (ct.c_uint64 * 8)()
                if (
                    api(device, ct.byref(count), buf)
                    or count.value > 1
                    or (count.value and ct.c_uint.from_buffer(buf).value != proc.pid)
                ):
                    raise RuntimeError("GPU busy or occupancy unknown")
                if count.value and buf[1] < 1 << 60:
                    peak = max(peak, buf[1])
            time.sleep(0.05)
    finally:
        nv.nvmlShutdown()
    return peak or None


def gpu_name():
    """Resolve the authorized UUID to a public product name before the launch timer."""
    nv = ct.CDLL("libnvidia-ml.so.1")
    if nv.nvmlInit_v2():
        raise RuntimeError("NVML unavailable")
    try:
        device, name = ct.c_void_p(), ct.create_string_buffer(256)
        if (
            nv.nvmlDeviceGetHandleByUUID(os.environ["CUDA_VISIBLE_DEVICES"].encode(), ct.byref(device))
            or nv.nvmlDeviceGetName(device, name, len(name))
            or not name.value
        ):
            raise RuntimeError("GPU model unavailable")
        return name.value.decode()
    finally:
        nv.nvmlShutdown()


def validate(folder, meta):
    if meta["count"] != 32 or set(meta["hashes"]) != {
        "weights.pt",
        "x.bin",
        "y.bin",
        "model.axir",
        "model.onnx",
    }:
        raise ValueError("incomplete fixture")
    for fname, digest in meta["hashes"].items():
        if hashlib.sha256((folder / fname).read_bytes()).hexdigest() != digest:
            raise ValueError("changed fixture")
    for key, filename in (("shape", "x.bin"), ("output", "y.bin")):
        shape = meta[key]
        if (
            len(shape) != 2
            or any(type(v) is not int or v <= 0 for v in shape)
            or math.prod(shape) * 128 != (folder / filename).stat().st_size
        ):
            raise ValueError("wrong bank dimensions")
    x = np.fromfile(folder / "x.bin", "<f4").reshape(32, *meta["shape"])
    if not np.isfinite(x).all() or len({t.tobytes() for t in x}) != 32:
        raise ValueError("expected 32 distinct finite inputs")
    ref = np.fromfile(folder / "y.bin", "<f4").reshape(32, *meta["output"])
    if not np.isfinite(ref).all():
        raise ValueError("nonfinite reference")
    return ref


def verify(ref, result, samples, repeats, check, order=None):
    if result.shape != (33, *ref.shape[1:]) or len(samples) != repeats or min(samples) <= 0:
        raise ValueError("short measurement")
    expected = np.concatenate([ref, ref[:1]])
    if not np.isfinite(result).all() or not np.allclose(result, expected, atol=2e-5, rtol=1e-4):
        raise ValueError("output mismatch")
    sums = result[:32].sum(axis=(1, 2), dtype=np.float64)
    if order is not None:
        expected_sums = np.concatenate([np.resize(sums, n) for n in (4096, 100, repeats)])
        if order.shape != expected_sums.shape or not np.allclose(
            order, expected_sums, atol=1e-8, rtol=1e-10
        ):
            raise ValueError("incorrect per-request reduction")
    total = sum(sum(sums[i % 32] for i in range(n)) for n in (4096, 100, repeats))
    if not math.isclose(total, check, abs_tol=1e-5, rel_tol=1e-8):
        raise ValueError("timed output checksum mismatch")
    return float(np.abs(result - expected).max())


def thread_count(meta, mode, budget):
    # The cap is shared. AXON only tiles independent rows with a full tile per worker.
    if mode in ("axon", "fused", *CPU_EXTRA) and (meta["workload"] == "attention" or meta["shape"][0] < budget):
        return 1
    return 1 if mode in ("bridge", "fixed-python") else budget


def worker(args, path, mode, meta, ref):
    env = dict(
        os.environ,
        METAL_AOTI=str(path / "model.pt2"),
        METAL_AUDIT_ORDER="1" if args.audit_order else "0",
    )
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[var] = str(args.threads)
    if args.device == "cuda":
        from inference_warp import idle

        idle()
        gpu = gpu_name()
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    native = mode in NATIVE
    exe = (
        [str(args.bin / "axon_metal_native")]
        if native
        else [sys.executable, "-B", str(HERE / "metal_worker.py")]
    )
    with tempfile.TemporaryFile() as log:
        epoch = time.perf_counter_ns()
        cmd = exe + [
            args.device,
            mode,
            str(epoch),
            str(args.samples),
            str(thread_count(meta, mode, args.threads)),
        ]
        cmd += [str(n) for n in (*meta["shape"], *meta["output"])] if native else [str(args.bin)]
        with tempfile.TemporaryFile() as stdout:
            proc = subprocess.Popen(cmd, cwd=path, env=env, stdout=stdout, stderr=log)
            try:
                deadline = time.monotonic() + 300
                peak = monitor(proc, deadline) if args.device == "cuda" else None
                status = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if status:
                log.seek(0)
                raise RuntimeError(log.read().decode(errors="replace")[-1200:])
            stdout.seek(0)
            row = json.load(stdout)
    if args.device == "cuda":
        row["gpu_model"] = gpu
    if mode == "build":
        return row
    outputs = np.fromfile(path / "got.bin", "<f4").reshape(33, *meta["output"])
    (path / "got.bin").unlink()
    times = row.pop("samples")
    order = None
    if args.audit_order:
        order = np.fromfile(path / "order.bin", dtype="<f8")
        (path / "order.bin").unlink()
    row["audit_order"] = args.audit_order
    row["max_abs"] = verify(ref, outputs, times, args.samples, row["checksum"], order)
    row["vram_sampled_bytes"] = peak
    if meta["workload"] == "mnist":
        row["top1_mismatch"] = int((ref.argmax(-1) != outputs[:32].argmax(-1)).sum())
        if row["top1_mismatch"]:
            raise ValueError("classifier top-1 mismatch")
    row["warm_ns"] = dict(
        zip(
            ("p50", "p95", "p99", "max"),
            map(int, np.percentile(times, [50, 95, 99, 100], method="inverted_cdf")),
        )
    )
    row["warm_total_ns"] = sum(times)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", type=Path)
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, choices=(1, 4), default=1)
    p.add_argument("--modes", choices=NATIVE + PYTHON, nargs="+", required=True)
    p.add_argument(
        "--prebuild-aoti",
        action="store_true",
        help="build one temporary package before paired aoti trials",
    )
    p.add_argument(
        "--audit-order",
        action="store_true",
        help="diagnostic only: retain each timed FP64 reduction and verify its position",
    )
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--samples", type=int, default=2000)
    args = p.parse_args()
    args.bin = args.bin.resolve(strict=True)
    if not 1 <= args.rounds <= 100 or not 1 <= args.samples <= 100000:
        p.error("invalid sample count")
    if args.device == "cuda" and args.threads != 1:
        p.error("GPU runner requires one host thread")
    if "fixed-python" in args.modes and args.threads != 1:
        p.error("fixed-python requires one CPU thread")
    if args.prebuild_aoti:
        if "build" in args.modes or "aoti" not in args.modes:
            p.error("--prebuild-aoti requires aoti without a separate build mode")
    elif "aoti" in args.modes and (
        "build" not in args.modes or args.modes.index("aoti") < args.modes.index("build")
    ):
        p.error("use --modes build aoti --rounds 1 to compile and load the same package")
    if args.device == "cuda" and set(args.modes).intersection(("fused", "native-python", "fixed-python") + CPU_EXTRA):
        p.error("CPU path on CUDA")
    if args.device == "cpu" and set(args.modes).intersection(("graph", "replay") + GPU_EXTRA):
        p.error("CUDA path on CPU")
    sys.path.insert(0, str(HERE.parents[1] / "tests"))
    meta = json.loads((args.fixture / "meta.json").read_text())
    ref = validate(args.fixture, meta)
    attention = {"blocked", "vectorized", *GPU_ATTENTION}
    if meta["workload"] == "attention":
        if "fixed-python" in args.modes or set(args.modes).intersection(set(NATIVE) - attention - {"axon", "session"}):
            p.error("use an explicit attention candidate for this fixture")
    elif set(args.modes) & attention:
        p.error("attention path requires an attention fixture")
    if "build" in args.modes and args.rounds != 1:
        p.error("build is a one-shot conversion, use one round")
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        for x in ("meta.json", *meta["hashes"]):
            (dest / x).symlink_to((args.fixture / x).resolve())
        package = {}
        if args.prebuild_aoti:
            setup = worker(args, dest, "build", meta, ref)
            package = dict(
                aoti_build_ns=setup["build_ns"],
                aoti_sha256=hashlib.sha256((dest / "model.pt2").read_bytes()).hexdigest(),
            )
        for i in range(args.rounds):
            for j, mode in enumerate(args.modes if not i % 2 else reversed(args.modes)):
                if (
                    mode == "aoti"
                    and package
                    and hashlib.sha256((dest / "model.pt2").read_bytes()).hexdigest()
                    != package["aoti_sha256"]
                ):
                    raise RuntimeError("compiled package changed between trials")
                row = worker(args, dest, mode, meta, ref)
                print(
                    json.dumps(
                        dict(
                            round=i,
                            position=j,
                            mode=mode,
                            fixture=args.fixture.name,
                            device=args.device,
                            threads=args.threads,
                            samples=args.samples,
                            input_sha256=meta["hashes"]["x.bin"],
                            model_sha256=meta["hashes"]["model.axir"],
                            **package,
                            **row,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
