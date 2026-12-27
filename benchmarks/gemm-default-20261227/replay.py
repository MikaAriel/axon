"""Time calibration and three clean process reads in the same private cache."""
import json
import subprocess
import sys
import tempfile
import time

import axon
import numpy as np


def make(dtype):
    raw = np.empty(128 * 128 + 64, dtype=dtype)
    offset = (-raw.ctypes.data % 64) // raw.itemsize
    return raw[offset:offset + 128 * 128].reshape(128, 128)


def run(directory, dtype, mode):
    a, b, c = [make(dtype) for _ in range(3)]
    a.fill(1)
    b.fill(2)
    c.fill(0)
    start = time.perf_counter_ns()
    rt = axon.Runtime(cache_directory=directory, calibrate=mode == "train",
                      tune_kernels=True, cache_only=mode != "train")
    plan = rt.prepare_matmul(a, b, out=c, expected_calls=1000)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    plan.execute()
    assert (c == 256).all()
    info = json.loads(plan.diagnostics())
    print(dtype, mode, plan.provider, plan.kernel, round(elapsed, 3), info["kernel_cache"],
          info["cache"], info["reason"], info["calibration_peak_bytes"],
          [(k, candidate["reason"], candidate["fingerprint_ns"])
           for k, candidate in info["candidates"].items() if k != "axon"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory() as root:
            for dtype in ("f", "d"):
                for mode in ("train", "replay", "replay", "replay"):
                    subprocess.run([sys.executable, "-B", __file__, root, dtype, mode], check=True)
    else:
        run(*sys.argv[1:])
