#!/usr/bin/env python3
"""Synthetic FP32 inference, host input to consumed host result, one process per backend."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

import numpy as np

SCRIPT = Path(__file__).resolve()
ARTIFACT = {"axon": "model.axir", "aoti": "model.pt2", "ort": "model.onnx",
            "tensorrt": "model.plan"}
BACKENDS = ("axon", "eager", "compile", "aoti", "ort", "tensorrt")
AXON_OPTIONS = ("--fuse-cpu", "--tune", "--replay", "--profile-cuda", "--activity", "--duplex",
                "--blas-lt", "--fuse-linear-bias", "--fuse-add-norm")
ATOL, RTOL = 2e-5, 1e-4
SEED = 1976


def model(width, workload):
    import torch
    from torch import nn

    class Product(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", torch.randn(width, width) / math.sqrt(width))

        def forward(self, x):
            return x @ self.w

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("k", torch.randn(width, width))
            self.register_buffer("v", torch.randn(width, width))

        def forward(self, x):
            return nn.functional.scaled_dot_product_attention(x, self.k, self.v)

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Linear(width, 2 * width)
            self.down = nn.Linear(2 * width, width)
            self.norm = nn.LayerNorm(width, elementwise_affine=workload == "mlp")

        def forward(self, x):
            return self.norm(self.down(self.up(x).relu()) + x)

    cls = {"gemm": Product, "attention": Attention, "mlp": Residual, "mlp-no-affine": Residual}
    return cls[workload]().eval()


def fixture(shape, workload):
    import torch
    torch.manual_seed(SEED)
    net = model(shape[1], workload)
    # Nonuniform affine parameters avoid a trivial zero checksum.
    if workload == "mlp":
        net.norm.weight.uniform_(0.5, 1.5)
        net.norm.bias.uniform_(-0.25, 0.25)
    torch.save(net.state_dict(), "weights.pt")
    for i in range(2):
        x = torch.randn(*shape)
        x.numpy().tofile(f"input{i}")
        net(x).numpy().tofile(f"reference{i}")
    return dict(torch=str(torch.__version__), cuda_build=torch.version.cuda)


def load_model(width, workload):
    import torch
    net = model(width, workload)
    net.load_state_dict(torch.load("weights.pt", weights_only=True, map_location="cpu"))
    return net


def build(backend, device, x, workload):
    import torch
    if backend == "axon":
        from axon_export import export
    if backend == "ort":
        import onnx
    if backend == "aoti":
        import torch._inductor
    start = clock()
    net = load_model(x.shape[1], workload)
    path = ARTIFACT[backend]
    if backend == "ort":
        torch.onnx.export(net, (x,), path, dynamo=False, input_names=["x"], output_names=["y"],
                          opset_version=17)
        onnx.checker.check_model(path)
    else:
        target = "cpu" if backend == "axon" else device
        program = torch.export.export(net.to(target), (x.to(target),))
        if backend == "axon":
            export(program, path)
        else:
            torch._inductor.aoti_compile_and_package(program, package_path=path)
    return dict(build_ns=clock() - start, **({"onnx": onnx.__version__} if backend == "ort" else {}))


def prepare_torch(backend, device, shape, workload):
    import torch
    if backend == "aoti":
        # A fresh process has no compiler-side imports. PyTorch 2.10's loader
        # references the codecache submodule without first importing it.
        import torch._inductor.codecache
        run = torch._inductor.aoti_load_package(ARTIFACT[backend])
    else:
        run = load_model(shape[1], workload).to(device)
        if backend == "compile":
            run = torch.compile(run, backend="inductor", dynamic=False, fullgraph=True)
    return lambda x: run(torch.from_numpy(x).to(device)).cpu().numpy()


def prepare_ort(device):
    import onnxruntime as ort
    providers = ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    if device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ORT has no CUDAExecutionProvider")
        providers = [("CUDAExecutionProvider", {"use_tf32": "0"})]
        opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(ARTIFACT["ort"], opts, providers=providers)
    session.disable_fallback()
    if device == "cuda" and session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ORT fell back to CPU")
    return lambda x: session.run(["y"], {"x": x})[0]


def tensorrt(shape, compile_engine):
    import tensorrt as trt
    import torch
    version = tuple(map(int, trt.__version__.split(".")[:2]))
    if version[0] != 10 or (torch.cuda.get_device_capability() == (7, 0) and version > (10, 4)):
        raise RuntimeError("Requires TensorRT 10.x, at most 10.4 on SM70")
    logger = trt.Logger(trt.Logger.WARNING)
    path = Path(ARTIFACT["tensorrt"])
    if compile_engine:
        start = clock()
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(Path(ARTIFACT["ort"]).read_bytes()):
            raise RuntimeError("TensorRT rejected ONNX")
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT build failed")
        path.write_bytes(bytes(plan))
        return dict(engine_build_ns=clock() - start)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(path.read_bytes())
    ctx = engine.create_execution_context()
    x, y = (torch.empty(shape, device="cuda", dtype=torch.float32) for _ in range(2))
    for name, buffer in (("x", x), ("y", y)):
        if (tuple(engine.get_tensor_shape(name)) != tuple(shape)
                or engine.get_tensor_dtype(name) != trt.float32
                or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
                or not ctx.set_tensor_address(name, buffer.data_ptr())):
            raise RuntimeError("Unexpected TensorRT binding")
    stream = torch.cuda.Stream()

    def run(host):
        # Keep lifetime from runtime to execution context through every enqueue.
        with torch.cuda.stream(stream):
            x.copy_(torch.from_numpy(host))
            if not ctx.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT enqueue failed")
            return y.cpu().numpy()

    return run, (runtime, engine, logger)


def peak_rss_kib():
    # ru_maxrss may include the old process image across exec on Linux.
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("missing Linux VmHWM")


def measure(backend, inputs, config):
    device, warmup, repeats = config["device"], config["warmup"], config["repeats"]
    versions = {}
    if backend == "ort":
        import onnxruntime as ort
        versions["onnxruntime"] = ort.__version__
    elif backend == "tensorrt":
        import tensorrt as trt
        versions["tensorrt"] = trt.__version__
    start = clock()
    if backend == "ort":
        run = prepare_ort(device)
    elif backend == "tensorrt":
        run, owners = tensorrt(inputs[0].shape, False)
    else:
        run = prepare_torch(backend, device, inputs[0].shape, config["workload"])
    prepare_ns = clock() - start

    def timed():
        start = clock()
        output = run(inputs[0])
        checksum = float(output.sum(dtype=np.float64))
        return clock() - start, checksum, output

    first_ns, first_sum, out = timed()
    for _ in range(warmup):
        timed()
    samples = []
    for _ in range(repeats):
        ns, checksum, out = timed()
        samples.append(ns)
        if not math.isclose(checksum, first_sum, abs_tol=1e-6):
            raise ValueError("Output checksum changed on repeated input")
    rss = peak_rss_kib()
    samples.sort()
    for i in range(2):
        if i:
            out = run(inputs[i])
        if out.dtype != np.float32 or out.shape != inputs[i].shape:
            raise ValueError("Unexpected backend output format")
        out.tofile(f"{backend}{i}")
    return dict(prepare_ns=prepare_ns, first_ns=first_ns, checksum=checksum, rss_kib=rss,
                **{f"p{p}_ns": samples[(p * repeats - 1) // 100] for p in (50, 95, 99)}, **versions)


def worker(task, config):
    shape, device = config["shape"], config["device"]
    if task != "ort":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.set_grad_enabled(False)
    if task == "fixture":
        return fixture(shape, config["workload"])
    inputs = [np.fromfile(f"input{i}", np.float32).reshape(shape) for i in range(2)]
    if task == "build_tensorrt":
        return tensorrt(shape, True)
    if task.startswith("build_"):
        return build(task[6:], device, torch.from_numpy(inputs[0]), config["workload"])
    if task == "ort":
        return measure(task, inputs, config)
    with torch.inference_mode():
        return measure(task, inputs, config)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(folder, backend, row):
    errors = []
    for i in range(2):
        ref = np.fromfile(folder / f"reference{i}", np.float32)
        got = np.fromfile(folder / f"{backend}{i}", np.float32)
        if (got.shape != ref.shape or not np.isfinite(got).all()
                or not np.allclose(got, ref, rtol=RTOL, atol=ATOL)):
            raise ValueError(f"{backend} failed output validation on input {i}")
        if not i and not math.isclose(got.sum(dtype=np.float64), row["checksum"], abs_tol=1e-6):
            raise ValueError("Invalid consumed checksum")
        errors.append(float(np.abs(got - ref).max()))
    for key in ("prepare_ns", "first_ns", "rss_kib", "p50_ns", "p95_ns", "p99_ns"):
        if row[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if not row["p50_ns"] <= row["p95_ns"] <= row["p99_ns"]:
        raise ValueError("Invalid percentile order")
    row.update(max_abs_errors=errors, cold_ns=row["prepare_ns"] + row["first_ns"], status="ok")


def sample_process(command, folder, env):
    """Sample the executing child only. A missed or unsupported sample is never zero."""
    import pynvml as nv

    interval_ms = 10
    samples = peak = 0
    try:
        nv.nvmlInit()
        try:
            handle = nv.nvmlDeviceGetHandleByUUID(env["CUDA_VISIBLE_DEVICES"])
            with tempfile.TemporaryFile() as stream:
                with subprocess.Popen(command, cwd=folder, env=env, stdout=stream) as child:
                    while child.poll() is None:
                        for process in nv.nvmlDeviceGetComputeRunningProcesses(handle):
                            if process.pid == child.pid:
                                used = process.usedGpuMemory
                                if type(used) is not int or not 0 <= used < 2**64 - 1:
                                    raise RuntimeError("per-process VRAM unavailable")
                                peak = max(peak, used)
                                samples += 1
                        try:
                            child.wait(timeout=interval_ms / 1000)
                        except subprocess.TimeoutExpired:
                            pass
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, command)
                if not peak:
                    raise RuntimeError("no positive VRAM sample for child PID")
                stream.seek(0)
                return stream.read(), dict(samples=samples, requested_interval_ms=interval_ms,
                                           observed_peak_bytes=peak)
        finally:
            nv.nvmlShutdown()
    except nv.NVMLError as exc:
        raise RuntimeError("NVML sampling failed") from exc


def compare(folder, args):
    config = dict(shape=[args.rows, args.width], device=args.device, workload=args.workload,
                  warmup=args.warmup, repeats=args.repeats)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TORCHINDUCTOR_COMPILE_THREADS="1", NVIDIA_TF32_OVERRIDE="0")
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    def launch(task, command=None, *, timed=False):
        if command is None:
            command = [sys.executable, "-B", SCRIPT, "--worker", task, json.dumps(config)]
        child_env = dict(env, TORCHINDUCTOR_CACHE_DIR=str(folder / task))
        vram = None
        if timed and args.sample_vram:
            output, vram = sample_process(command, folder, child_env)
        else:
            output = subprocess.check_output(command, cwd=folder, env=child_env)
        if not output.strip():
            raise ValueError("Missing benchmark output")
        result = json.loads(output.splitlines()[-1])
        if not isinstance(result, dict):
            raise ValueError("Missing benchmark fields")
        if vram is not None:
            result["process_vram"] = vram
        return result

    report = dict(schema="axon.inference.v1", **config, sample_vram=args.sample_vram,
                  seed=SEED, threads=1, atol=ATOL, rtol=RTOL,
                  python=platform.python_version(), numpy=np.__version__, arch=platform.machine(),
                  harness_sha256=digest(SCRIPT), **launch("fixture"))
    report["input_sha256"] = [digest(folder / f"input{i}") for i in range(2)]
    report["weights_sha256"] = digest(folder / "weights.pt")
    rows = report["results"] = {}
    for backend in args.backends:
        if backend == "tensorrt" and args.device == "cpu":
            rows[backend] = dict(status="skipped", reason="requires CUDA")
            continue
        deps = {"ort": ["onnx", "onnxruntime"], "tensorrt": ["onnx", "tensorrt"]}.get(backend, [])
        missing = [dep for dep in deps if importlib.util.find_spec(dep) is None]
        if missing:
            rows[backend] = dict(status="skipped", reason=f"missing {', '.join(missing)}")
            continue
        row = rows[backend] = {}
        try:
            if backend in ARTIFACT:
                if backend == "tensorrt":
                    row.update(launch("build_ort"))
                row.update(launch("build_" + backend))
                row["artifact_sha256"] = digest(folder / ARTIFACT[backend])
            if backend == "axon":
                row.update(binary_sha256=digest(args.binary), options=args.axon_option)
                expected_payload = hashlib.sha256((folder / ARTIFACT[backend]).read_bytes()[64:]).hexdigest()
                for i in range(2):
                    raw = launch(backend, [args.binary, ARTIFACT[backend], f"input{i}", f"axon{i}",
                                           str(0 if i else args.warmup), str(1 if i else args.repeats),
                                           "-1" if args.device == "cpu" else "0", *args.axon_option], timed=not i)
                    if raw["diagnostics"]["device"] != (-1 if args.device == "cpu" else 0):
                        raise ValueError("Unexpected AXON execution device")
                    if raw["diagnostics"]["payload_sha256"] != expected_payload:
                        raise ValueError("Unexpected AXIR payload")
                    if not i:
                        row.update(raw)
            else:
                row.update(launch(backend, timed=True))
            validate(folder, backend, row)
        except (subprocess.CalledProcessError, OSError, KeyError, ValueError, RuntimeError) as exc:
            print(f"{backend}: {exc}", file=sys.stderr)
            rows[backend] = dict(status="error", reason=type(exc).__name__)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=Path("build/axon_infer"))
    cli.add_argument("--backends", nargs="+", choices=BACKENDS, default=BACKENDS)
    cli.add_argument("--axon-option", action="append", choices=AXON_OPTIONS, default=[],
                     help="forward one switch to axon_infer, e.g. --axon-option=--fuse-cpu")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--sample-vram", action="store_true", help="sample execution PID via NVML")
    cli.add_argument("--workload", choices=("mlp", "mlp-no-affine", "gemm", "attention"), default="mlp")
    cli.add_argument("--host-tokens", type=int, help="AXON split-attention CPU prefix on CUDA")
    cli.add_argument("--rows", type=int, default=8)
    cli.add_argument("--width", type=int, default=64)
    cli.add_argument("--warmup", type=int, default=50)
    cli.add_argument("--repeats", type=int, default=1000)
    args = cli.parse_args()
    if min(args.rows, args.width, args.repeats) <= 0 or args.warmup < 0:
        cli.error("invalid shape or sample count")
    if len(args.backends) != len(set(args.backends)):
        cli.error("duplicate backend")
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if args.device == "cuda" and (not visible or "," in visible):
        cli.error("set CUDA_VISIBLE_DEVICES to one idle GPU")
    if args.sample_vram:
        uuid = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
        if args.device != "cuda" or not re.fullmatch(uuid, os.getenv("CUDA_VISIBLE_DEVICES", "")):
            cli.error("--sample-vram requires --device cuda and exactly one full GPU UUID")
        if importlib.util.find_spec("pynvml") is None:
            cli.error("--sample-vram requires nvidia-ml-py")
    if args.host_tokens is not None:
        if (args.workload != "attention" or args.device != "cuda" or "axon" not in args.backends
                or not 0 <= args.host_tokens < args.width):
            cli.error("host tokens require AXON CUDA attention and 0 <= prefix < width")
        args.axon_option.append(f"--host-tokens={args.host_tokens}")
    args.binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        report = compare(Path(tmp), args)
    print(json.dumps(report, indent=2, allow_nan=False))
    statuses = {row["status"] for row in report["results"].values()}
    return int("error" in statuses or "ok" not in statuses)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        sys.path.insert(0, str(SCRIPT.parents[2] / "python"))
        print(json.dumps(worker(sys.argv[2], json.loads(sys.argv[3])), allow_nan=False))
    else:
        raise SystemExit(main())
