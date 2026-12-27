"""Compare fixed-B FP32 batches from host to host after plan preparation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

from benchmark_gpu_policy import policy

SCHEMA = "axon.gemm-host-batch.v1"
MODES = ("numpy", "numpy_flat", "cpu_flat", "cuda_flat", "cuda_slots")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def order(index):
    start = (index // 2) % len(MODES)
    names = MODES[start:] + MODES[:start]
    return names[::-1] if index % 2 else names


def measure(size, device):
    import axon
    import numpy as np
    threads = {name: os.environ.get(name) for name in THREADS}
    if set(threads.values()) != {"1"}:
        raise ValueError("set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1")
    rng = np.random.default_rng(457091)
    rt = axon.Runtime(cuda_ordinal=device)
    g = rt.cuda
    count = 64
    a = np.empty((count, size, size), np.float32)
    out = np.empty_like(a)
    x, y = a.reshape(-1, size), out.reshape(-1, size)
    def random_array(shape):
        return rng.integers(-3, 4, shape, dtype=np.int8).astype(np.float32)
    b = random_array((size, size))
    a[:] = random_array(a.shape)
    cpu = rt.prepare_matmul(x, b, out=y, expected_calls=10)
    slots = rt.prepare_gemm_pipeline(size, b, slots=2)
    inp, weight, dest = g.empty(x.shape, x.dtype), g.upload(b), g.empty(y.shape, y.dtype)
    cuda = g.prepare_matmul(inp, weight, out=dest)
    def device_flat():
        inp.copy_from(x)
        cuda.execute().to_host(out=y)
    methods = dict(numpy=lambda: np.matmul(a, b, out=out), numpy_flat=lambda: np.matmul(x, b, out=y),
                   cpu_flat=cpu.execute, cuda_flat=device_flat, cuda_slots=lambda: slots.execute(a, out=out))
    blocks = []
    for i in range(-1, len(MODES) * 2):
        a[:] = random_array(a.shape)
        ref = a @ b
        row = []
        for mode in order(i):
            out.fill(np.nan)
            start = clock()
            methods[mode]()
            elapsed = clock() - start
            np.testing.assert_array_equal(out, ref)
            row.append([mode, elapsed, hashlib.sha256(out).hexdigest()])
        if i >= 0:
            blocks.append(row)
    config = getattr(np.__config__, "CONFIG", {}).get("Build Dependencies", {}).get("blas", {})
    return policy.seal(dict(schema=SCHEMA, size=size, batch=count, seed=457091,
                            identity=policy.identity(g), boot=policy.boot(), threads=threads,
                            cpu_count=len(os.sched_getaffinity(0)), numpy=np.__version__,
                            blas={k: config.get(k) for k in ("name", "version")},
                            cpu_provider=cpu.provider, blocks=blocks))


def verify(doc):
    policy.check(doc["schema"] == SCHEMA and doc["fingerprint"] == policy.seal(doc)["fingerprint"]
                 and doc["batch"] == 64 and doc["size"] in (128, 256)
                 and len(doc["blocks"]) == 2 * len(MODES)
                 and all(doc["threads"][key] == "1" for key in THREADS))
    sums = {mode: [] for mode in MODES}
    outputs = set()
    for i, row in enumerate(doc["blocks"]):
        policy.check(tuple(r[0] for r in row) == order(i) and len({r[2] for r in row}) == 1)
        policy.check(policy.valid_digest(row[0][2]) and row[0][2] not in outputs)
        outputs.add(row[0][2])
        for mode, ns, _ in row:
            policy.check(policy.positive(ns))
            sums[mode].append(ns)
    return {mode: median(ns) for mode, ns in sums.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--size", type=int, choices=(128, 256), default=128)
    cli.add_argument("--verify", type=Path)
    args = cli.parse_args()
    if args.verify:
        print(json.dumps(verify(json.loads(args.verify.read_bytes()))))
    else:
        data = measure(args.size, args.device)
        verify(data)
        print(json.dumps(data))
