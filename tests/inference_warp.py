"""Check synthetic FP32 row reductions through the native inference CLI.

Run python3 tests/inference_warp.py /path/to/axon_infer for CPU checks.
For an authorized idle GPU set AXON_TEST_CUDA=1 and CUDA_VISIBLE_DEVICES
to its full UUID, then append --cuda. A snapshot cannot detect reservations.
"""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time


def idle():
    uuid = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if os.getenv("AXON_TEST_CUDA") != "1" or not re.fullmatch(
            r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid):
        raise RuntimeError("explicit opt-in and a single full GPU UUID required")
    nv = ct.CDLL("libnvidia-ml.so.1")

    def check(ok):
        if not ok:
            raise RuntimeError("cannot verify an idle display-free GPU")

    check(nv.nvmlInit_v2() == 0)
    try:
        handle, active = ct.c_void_p(), ct.c_uint()
        check(nv.nvmlDeviceGetHandleByUUID(uuid.encode(), ct.byref(handle)) == 0)
        for _ in range(25):
            check(nv.nvmlDeviceGetDisplayActive(handle, ct.byref(active)) == 0 and not active.value)
            for query in (nv.nvmlDeviceGetComputeRunningProcesses_v3, nv.nvmlDeviceGetGraphicsRunningProcesses_v3):
                count = ct.c_uint()
                check(query(handle, ct.byref(count), None) == 0 and not count.value)
            usage = (ct.c_uint * 2)()
            check(nv.nvmlDeviceGetUtilizationRates(handle, usage) == 0)
            if not any(usage):
                return
            time.sleep(0.2)
        raise RuntimeError("GPU remains active")
    finally:
        nv.nvmlShutdown()


def floats(values):
    return struct.pack(f"<{len(values)}f", *values)


def fixture(op, rows, cols, epsilon=1e-5):
    gamma = [1 + (j % 5 - 2) / 4 for j in range(cols)] if op == 8 and cols in (7, 32) else []
    beta = [(j % 7 - 3) / 8 for j in range(cols)] if op == 8 and cols in (31, 32) else []
    weights = [v for v in (gamma, beta) if v]
    raw = b"".join(map(floats, weights))
    shapes = [(rows, cols)] + [(1, cols)] * len(weights) + [(rows, 1 if op == 1 else cols)]
    body = b"".join(struct.pack("<III", m, n, n) for m, n in shapes)
    absent = 2**64 - 1
    body += struct.pack("<IIQQQdd", op, 1, 0, 1 if gamma else absent,
                        len(weights) if beta else absent, epsilon, 1) + raw
    header = struct.pack("<8sIIIIQ32s", b"AXONIR1\0", 1, 32, len(weights), 1,
                         len(raw), hashlib.sha256(body).digest())
    return header + body, gamma, beta


def inputs_and_reference(op, rows, cols, gamma, beta):
    inputs, expected = [], []
    for i in range(rows):
        # Constant rows, large common offsets and uneven tails.
        row = [(-0.0, 2**20, 2**20 + j / 8, (-1)**j * 128, ((j + i) % 11 - 5) / 8)[i % 5]
               for j in range(cols)]
        if op == 8 and i >= 5:
            # Constant, overflowing difference, overflowing unscaled square,
            # and a tiny spread dominated by epsilon.
            largest = float.fromhex("0x1.fffffep+127")
            row = [(largest, (-1)**j * largest, (-1)**j * 2**110, (-1)**j * 2**-70)[i - 5]
                   for j in range(cols)]
        inputs.extend(row)
        if op == 1:
            expected.append(sum(row))
        elif op == 5:
            e = [math.exp(x - max(row)) for x in row]
            expected.extend(x / sum(e) for x in e)
        else:
            mean = sum(row) / cols
            std = math.sqrt(sum((x - mean)**2 for x in row) / cols + 1e-5)
            expected.extend((x - mean) / std * (gamma[j] if gamma else 1) + (beta[j] if beta else 0)
                            for j, x in enumerate(row))
    return floats(inputs), expected


def run(args, root, op, name, rows, cols):
    path, source, target = root / "model.axir", root / "x.raw", root / "y.raw"
    model, gamma, beta = fixture(op, rows, cols)
    data, expected = inputs_and_reference(op, rows, cols, gamma, beta)
    path.write_bytes(model)
    source.write_bytes(data)
    modes = ["cpu", "rows", "warp"] if args.cuda else ["cpu"]
    if args.cuda and op == 8 and cols <= 32:
        modes.append("fp32")
    for mode in modes:
        target.unlink(missing_ok=True)
        command = [args.binary, path, source, target, "0", "1"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        if mode != "cpu":
            idle()
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
            command.extend(["0", "--replay"])
            if mode in ("warp", "fp32"):
                command.append("--warp-rows")
            if mode == "fp32":
                command.append("--fp32-moments")
        row = json.loads(subprocess.check_output(command, env=env, timeout=60))
        output = target.read_bytes()
        actual = struct.unpack(f"<{len(expected)}f", output)
        if mode == "fp32":
            if not all(math.isfinite(x) and abs(x-y) <= 1e-5 + 1e-4*abs(y) for x, y in zip(actual, cpu)):
                raise AssertionError((name, rows, cols, "FP32 moments differ from CPU reference"))
        elif not all(math.isfinite(x) and math.isclose(x, y, rel_tol=2e-5, abs_tol=2e-6)
                     for x, y in zip(actual, expected)):
            raise AssertionError((name, mode, rows, cols, "reference mismatch"))
        if mode == "cpu":
            cpu = actual
            continue
        diag = row["diagnostics"]
        plan = diag["backend"]["plan"]
        kernel = name if mode == "warp" and cols <= 32 else "rows"
        if mode == "fp32":
            kernel = "warp_layer_norm_fp32"
        if (diag["device"] != 0 or diag["parity_probes"] != 2 or not plan["replay_calls"]
                or plan["capture_failures"] or plan["operator_kernels"] != [kernel]):
            raise AssertionError((name, mode, rows, cols, "unexpected execution plan"))
        if mode == "rows":
            original = output
        elif mode == "warp" and output != original:
            raise AssertionError((name, rows, cols, "GPU output differs from original reduction"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    args.binary = args.binary.resolve(strict=True)
    if args.cuda:
        idle()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for op, name in [(1, "warp_sum"), (5, "warp_softmax"), (8, "warp_layer_norm")]:
            for rows, cols in [(1, 1), (5, 7), (7, 31), (9, 32), (3, 33)]:
                run(args, root, op, name, rows, cols)
    print("15 synthetic row fixtures passed on CPU" + (" and CUDA" if args.cuda else " (CUDA disabled)"))


if __name__ == "__main__":
    main()
