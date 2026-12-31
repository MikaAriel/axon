"""Build fresh TensorRT plans on one authorized idle GPU using trusted local fixtures."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

CASES = {"mlp": (6, 32, 32), "resnet18-b1": (1, 150528, 1000), "resnet18-b32": (32, 150528, 1000)}


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def validate(root, tag):
    d = root / tag
    f = json.loads((d / "fixture.json").read_text())
    require(
        f["case"] == tag and f["rows"] == 32 and (f["batch"], f["inputs"], f["outputs"]) == CASES[tag],
        "invalid fixture shape or case",
    )
    for name in ("model.onnx", "x.f32", "y.f32"):
        require(digest(d / name) == f["files"][name], "fixture changed")
    for name, k in [("x.f32", "inputs"), ("y.f32", "outputs")]:
        require((d / name).stat().st_size == 32 * 4 * f[k], "wrong bank size")
    return f


def idle():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from inference_warp import idle as probe

    # A just-exited CUDA child can still contribute to the next NVML
    # utilization sample. Probe across a complete sampling interval before
    # spawning a new process. Each probe waits only on nonzero utilization,
    # never on an active process, active display or an unknown NVML result.
    probe()
    for _ in range(2):
        time.sleep(0.6)
        probe()


def bindings():
    try:
        import tensorrt as trt
    except ModuleNotFoundError:
        import tensorrt_bindings as trt
    require(trt.__version__.startswith("10.13.3"), "build and runtime must use TensorRT 10.13.3")
    return trt


def build(root, dst, tag):
    f = validate(root, tag)
    model = (root / tag / "model.onnx").read_bytes()
    require(not (dst / (tag + ".plan")).exists(), "use a fresh plan directory")
    idle()
    trt = bindings()
    log = trt.Logger(trt.Logger.ERROR)
    start = time.perf_counter_ns()
    builder = trt.Builder(log)
    builder.max_threads = 1
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, log)
    require(
        parser.parse(model) and network.num_inputs == network.num_outputs == 1, "ONNX parsing failed"
    )
    for t, cols in [(network.get_input(0), f["inputs"]), (network.get_output(0), f["outputs"])]:
        require(
            t.dtype == trt.float32 and tuple(t.shape) == (f["batch"], cols),
            "expected FP32 rank-two I/O",
        )
        t.allowed_formats = 1 << int(trt.TensorFormat.LINEAR)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.max_aux_streams = 0
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 128 << 20)
    require(
        not config.get_flag(trt.BuilderFlag.TF32) and config.max_aux_streams == 0,
        "invalid builder flags",
    )
    engine = builder.build_serialized_network(network, config)
    require(engine is not None, "TensorRT plan build failed")
    data = bytes(engine)
    elapsed = time.perf_counter_ns() - start
    with (dst / (tag + ".plan")).open("xb") as out:
        out.write(data)
    record = dict(
        case=tag,
        files=f["files"],
        tensorrt=trt.__version__,
        tf32=False,
        workspace_limit_bytes=128 << 20,
        aux_streams=0,
        build_ns=elapsed,
        plan_sha256=hashlib.sha256(data).hexdigest(),
        plan_bytes=len(data),
    )
    with (dst / (tag + ".json")).open("x") as out:
        json.dump(record, out)
    print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="trusted fixture directory")
    p.add_argument("output", type=Path, help="private plan directory for this GPU")
    p.add_argument("--cases", choices=sorted(CASES), nargs="+", default=list(CASES))
    p.add_argument("--cuda-idle", action="store_true", required=True)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.worker:
        require(len(args.cases) == 1, "one build per child")
        build(args.root, args.output, args.cases[0])
        return
    for tag in args.cases:
        subprocess.run(
            [
                sys.executable,
                "-B",
                __file__,
                args.root,
                args.output,
                "--cases",
                tag,
                "--worker",
                "--cuda-idle",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
