"""Compare whole FP32 outputs through axon_infer, using only synthetic AXIR.

CPU mode checks the fixture and CLI. On an authorized idle device only, set
AXON_TEST_CUDA=1 and CUDA_VISIBLE_DEVICES to one full UUID and add --cuda.
The benchmark alternates fresh baseline and candidate processes. Its closed
loop includes output reduction, not service deadlines or saturation.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
import tempfile
import time

# -I also works when the two offline test helpers travel together.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_warp import floats, idle

CASES = ("bias", "repeat", "broadcast", "narrow", "mixed")
ABSENT = (1 << 64) - 1


def verify_idle():
    # A just-exited runner may still appear in the first NVML sample.
    # Retry the entire display, process and utilization check exactly once.
    try:
        idle()
    except RuntimeError:
        time.sleep(1)
        idle()


def fixture(name, sample):
    """Return the model, input bytes, scalar reference and expected candidate kernels."""
    rows, cols = dict(bias=(257, 19), repeat=(129, 40), broadcast=(33, 33),
                      narrow=(513, 6), mixed=(33, 48))[name]
    x = [((i * 7 + 3 * sample) % 31 - 15) / 8 for i in range(rows * cols)]
    y = list(x)
    shapes, nodes, kernels, weights = [(rows, cols)], [], [], []
    rhs = bias = ABSENT
    if name in ("broadcast", "mixed"):
        width = 1 if name == "mixed" else cols
        rhs = len(shapes)
        shapes.append((3, width))
        weights.extend([(j % 11 + 1) / 8 for j in range(3 * width)])
    if name in ("bias", "mixed"):
        bias = len(shapes)
        shapes.append((1, cols))
        shifts = [((j * 5) % 13 - 6) / 4 for j in range(cols)]
        weights.extend(shifts)

    def node(op, batches=1, b=ABSENT):
        source = len(shapes) - 1 if nodes else 0
        nodes.append(struct.pack("<IIQQQdd", op, batches, source, b, ABSENT, 1e-5, 1))
        shapes.append((rows, cols))

    if name in ("repeat", "mixed", "broadcast"):
        rows *= 6
        node(26, 6)  # repeat_rows
        y *= 6
        if name == "repeat":
            kernels.append("repeat_rows_grid")
        elif name == "mixed":
            node(29, 2, rhs)
            y = [v * weights[i // cols // 2 % 3] for i, v in enumerate(y)]
            kernels.append("broadcast_mul_rows")
        else:
            node(30, 2, rhs)
            y = [v + weights[(i // cols // 2 % 3) * cols + i % cols] for i, v in enumerate(y)]
            kernels.append("broadcast_add_rows")
    if name in ("bias", "mixed"):
        node(18, b=bias)
        node(13)
        y = [v + shifts[i % cols] for i, v in enumerate(y)]
        y = [v / (1 + math.exp(-v)) for v in y]
        kernels.append("bias_silu")
    if name == "mixed":
        rows, cols = len(y) // 6, 6
        node(24, cols)  # nonterminal view
    if name == "narrow":
        node(8)
        for i in range(0, len(y), cols):
            row = y[i:i + cols]
            mean = sum(row) / cols
            std = math.sqrt(sum((v - mean) ** 2 for v in row) / cols + 1e-5)
            y[i:i + cols] = [(v - mean) / std for v in row]
        kernels.append("subwarp_layer_norm")
    if name in ("mixed", "narrow"):
        node(5)
        for i in range(0, len(y), cols):
            row = y[i:i + cols]
            vals = [math.exp(v - max(row)) for v in row]
            y[i:i + cols] = [v / sum(vals) for v in vals]
        kernels.append("subwarp_softmax")
    if name == "narrow":
        node(22, b=0)
        y = [a * b for a, b in zip(y, x)]
        y = [sum(y[i:i + cols]) for i in range(0, len(y), cols)]
        cols = 1
        node(1)
        kernels.extend(["compact_mul", "subwarp_sum"])
    raw = floats(weights)
    payload = (b"".join(struct.pack("<III", m, n, n) for m, n in shapes) +
               b"".join(nodes) + raw)
    header = struct.pack("<8sIIIIQ32s", b"AXONIR1\0", 1, 32, len(shapes) - 1 - len(nodes),
                         len(nodes), len(raw), hashlib.sha256(payload).digest())
    return header + payload, floats(x), y, kernels


def paired(args, root, name, sample):
    model, x, reference, kernels = fixture(name, sample)
    path, source, target = root / "m.axir", root / "x.f32", root / "y.f32"
    path.write_bytes(model)
    source.write_bytes(x)
    gpu = ["specialized", "baseline"] if sample % 2 else ["baseline", "specialized"]
    order = ["cpu", *gpu] if args.cuda else ["cpu"]
    reports, results = {}, {}
    for mode in order:
        cuda = mode != "cpu"
        target.unlink(missing_ok=True)
        command = [args.binary, path, source, target, "--warmup", str(args.warmup),
                   "--repeats", str(args.repeats)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        if cuda:
            verify_idle()
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
            command += ["--device", "cuda:0", "--warp-rows", "--compact-pointwise", "--packed-views"]
            if not args.chained:
                command.append("--replay")
            if mode == "specialized":
                command.append("--specialized-rows")
        report = json.loads(subprocess.check_output(command, env=env, timeout=90))
        data = target.read_bytes()
        actual = struct.unpack(f"<{len(reference)}f", data)
        if not all(math.isfinite(v) and math.isclose(v, ref, abs_tol=2e-6, rel_tol=2e-5)
                   for v, ref in zip(actual, reference)):
            raise AssertionError((name, mode, sample, "full scalar reference mismatch"))
        if not math.isclose(report["checksum"], sum(actual), rel_tol=1e-10, abs_tol=1e-8):
            raise AssertionError((name, mode, sample, "consumed output mismatch"))
        diagnostics = report.pop("diagnostics")
        if diagnostics["device"] != (0 if cuda else -1):
            raise AssertionError((name, mode, "wrong device"))
        report["arena_bytes"] = diagnostics["arena_bytes"]
        if cuda:
            plan = diagnostics["backend"]["plan"]
            specialized = mode == "specialized"
            if (diagnostics["parity_probes"] != 2 or plan["capture_failures"] or
                    bool(plan["replay_calls"]) != (not args.chained) or
                    plan["specialized_rows"] != specialized or
                    specialized and plan["operator_kernels"] != kernels):
                raise AssertionError((name, mode, "unexpected execution plan", plan))
            report["kernels"] = plan["operator_kernels"]
        report["output_sha256"] = hashlib.sha256(data).hexdigest()
        reports[mode], results[mode] = report, data
    if args.cuda and results["baseline"] != results["specialized"]:
        raise AssertionError((name, sample, "GPU output bytes changed"))
    return dict(case=name, pair=sample, order=order, elements=len(reference),
                input_sha256=hashlib.sha256(x).hexdigest(), reports=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--chained", action="store_true", help="skip graph capture in both GPU variants")
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    if not 1 <= args.pairs <= 100 or not 0 <= args.warmup <= 1000 or not 1 <= args.repeats <= 10000:
        parser.error("expected pairs 1..100, warmup 0..1000 and repeats 1..10000")
    cases = CASES if args.case == "all" else (args.case,)
    with tempfile.TemporaryDirectory() as directory:
        rows = [paired(args, Path(directory), name, sample)
                for name in cases for sample in range(args.pairs)]
    summary = {}
    if args.cuda:
        for name in cases:
            pairs = [r["reports"] for r in rows if r["case"] == name]
            changes = [100 * (1 - p["specialized"]["p50_ns"] / p["baseline"]["p50_ns"])
                       for p in pairs]
            summary[name] = dict(median_paired_reduction_percent=median(changes),
                                 p50_wins=sum(delta > 0 for delta in changes))
    print(json.dumps(dict(scope="synthetic_cli_checksum", cuda=args.cuda, replay=args.cuda and not args.chained,
                          pairs=args.pairs, warmup=args.warmup, repeats=args.repeats,
                          summary=summary, runs=rows), allow_nan=False))


if __name__ == "__main__":
    main()
