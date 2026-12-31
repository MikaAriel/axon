#!/usr/bin/env python3
"""Paired synthetic fixed-feature input pipelines for PyTorch CUDA training.

The AXON extension does the fixed CPU projection only. See train-input.md.
"""

import argparse
import ctypes as ct
import hashlib
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

import numpy as np

ROUTES = ("torch_cpu", "numpy", "axon", "torch_gpu", "resident")
EXTENDED_ROUTES = ROUTES + ("axon-direct", "axon-resident")
INPUTS, FEATURES, HOLDOUT, TARGET = 64, 32, 512, 0.80
RING = 2


def routes_for(args):
    return EXTENDED_ROUTES if getattr(args, "additional_routes", False) else ROUTES


def fixture(n, seed):
    # Dyadic data and bounded products make the projection exact in FP32.
    rng = np.random.default_rng(seed)
    raw = rng.integers(-8, 9, (n + HOLDOUT, INPUTS), dtype=np.int32)
    basis = rng.integers(-2, 3, (INPUTS, FEATURES), dtype=np.int32)
    exact = raw @ basis
    labels = (exact @ rng.integers(-3, 4, FEATURES, dtype=np.int32) > 0).astype(np.int64)
    return (
        raw.astype(np.float32) / 2,
        basis.astype(np.float32) / 16,
        exact.astype(np.float32) / 32,
        labels,
    )


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        if not np.isfinite(a).all():
            raise ValueError("nonfinite training evidence")
        h.update(a.tobytes())
    return h.hexdigest()


def validate_ids(parts, n, batch):
    if [len(p) for p in parts] != [min(n - i, batch) for i in range(0, n, batch)]:
        raise ValueError("lost or malformed batch")
    ids = np.concatenate(parts)
    if not np.array_equal(ids, np.arange(n)):
        raise ValueError("out of order, missing or duplicate samples")


class Projection:
    """Bound CPU source with two caller-owned destination tensors."""

    def __init__(self, axon, basis, outputs, rows):
        self.pool = axon.BufferPool(block_bytes=rows * INPUTS * 4, slots=1)
        self.source = self.pool.empty((rows, INPUTS), dtype="float32")
        self.plans = [axon.prepare_matmul(self.source, basis, out=out[:rows]) for out in outputs]

    def execute(self, data, slot):
        # The plan reads the CPU source synchronously. H2D only uses the output.
        np.copyto(self.source, data, casting="no")
        self.plans[slot].execute()


class Pipeline:
    def __init__(self, torch, axon, route, loader, raw, basis, labels, batch):
        self.torch, self.route, self.loader = torch, route, loader
        self.w, self.batch, self.n = torch.from_numpy(basis), batch, len(raw)
        self.kernel = None
        if route == "axon-resident":
            # A per-trial cache. Only the training split participates in its
            # identity. The classifier and its updates always stay in PyTorch.
            projected = torch.empty((self.n, FEATURES), dtype=torch.float32, pin_memory=True)
            axon.matmul(raw, basis, out=projected.numpy())
            self.cache_sha256 = digest(raw, basis, projected.numpy(), labels)
            self.x = projected.cuda()
            self.y = torch.from_numpy(labels).cuda()
            self.ids = torch.arange(self.n)
        elif route in ("resident", "torch_gpu"):
            self.w = self.w.cuda()
            if route == "resident":
                self.x = torch.from_numpy(raw).cuda() @ self.w
                self.y = torch.from_numpy(labels).cuda()
                self.ids = torch.arange(self.n)
        else:
            self.outputs = [
                torch.empty((batch, FEATURES), dtype=torch.float32, pin_memory=True)
                for _ in range(RING)
            ]
            self.arrays = [t.numpy() for t in self.outputs]
            self.fences = [torch.cuda.Event() for _ in range(RING)]
            self.pending = [False] * RING
            if route == "axon":
                sizes = {batch, self.n % batch} - {0}
                self.plans = {s: Projection(axon, basis, self.arrays, s) for s in sizes}
                self.kernel = {str(s): p.plans[0].kernel for s, p in self.plans.items()}
            elif route == "axon-direct":
                self.matmul, self.basis = axon.matmul, basis

    def batches(self):
        if self.route in ("resident", "axon-resident"):
            for i in range(0, self.n, self.batch):
                sl = slice(i, i + self.batch)
                yield self.x[sl], self.y[sl], self.ids[sl]
            return
        for i, (raw, target, ids) in enumerate(self.loader):
            if not raw.is_pinned() or not target.is_pinned():
                raise RuntimeError("loader did not return pinned batches")
            if self.route == "torch_gpu":
                x = raw.cuda(non_blocking=True) @ self.w
            else:
                slot = i % RING
                if self.pending[slot]:
                    self.fences[slot].synchronize()
                out = self.outputs[slot][: len(raw)]
                if self.route == "torch_cpu":
                    self.torch.mm(raw, self.w, out=out)
                elif self.route == "numpy":
                    np.matmul(raw.numpy(), self.w.numpy(), out=self.arrays[slot][: len(raw)])
                elif self.route == "axon":
                    self.plans[len(raw)].execute(raw.numpy(), slot)
                elif self.route == "axon-direct":
                    # Synchronous CPU access to the loader's pinned storage.
                    # Only the projected destination participates in async H2D.
                    self.matmul(raw.numpy(), self.basis, out=self.arrays[slot][: len(raw)])
                else:
                    raise ValueError("unknown input backend")
                x = out.cuda(non_blocking=True)
                self.fences[slot].record()
                self.pending[slot] = True
            yield x, target.cuda(non_blocking=True), ids


def guard():
    # Initial occupancy and authorization are checked separately before CUDA
    # initialization. During the run, allow only this process on that device.
    nv = ct.CDLL("libnvidia-ml.so.1")
    if nv.nvmlInit_v2():
        raise RuntimeError("NVML initialization failed")
    try:
        dev, display = ct.c_void_p(), ct.c_uint()
        uuid = os.environ["CUDA_VISIBLE_DEVICES"].encode()
        if (
            nv.nvmlDeviceGetHandleByUUID(uuid, ct.byref(dev))
            or nv.nvmlDeviceGetDisplayActive(dev, ct.byref(display))
            or display.value
        ):
            raise RuntimeError("GPU display or identity check failed")
        for query in (
            nv.nvmlDeviceGetComputeRunningProcesses_v3,
            nv.nvmlDeviceGetGraphicsRunningProcesses_v3,
        ):
            # One process fits. A larger count gives INSUFFICIENT_SIZE.
            count, buf = ct.c_uint(1), (ct.c_uint64 * 8)()
            if (
                query(dev, ct.byref(count), buf)
                or count.value > 1
                or (count.value and ct.c_uint.from_buffer(buf).value != os.getpid())
            ):
                raise RuntimeError("GPU shared or occupancy unknown")
    finally:
        nv.nvmlShutdown()


def model_for(torch, seed):
    torch.manual_seed(seed)
    model = torch.nn.Linear(FEATURES, 2).cuda()
    return model, torch.optim.SGD(model.parameters(), lr=0.1, foreach=False)


def step(torch, model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    opt.step()
    return logits.detach(), loss.detach()


def snapshot(*tensors):
    return digest(*(t.detach().cpu().numpy() for t in tensors))


def audit(pipe, seed, exact, labels):
    """Untimed full input check and first ten optimizer updates."""
    torch = pipe.torch
    model, opt = model_for(torch, seed)
    checks = [snapshot(*model.parameters())]
    seen = []
    for i, (x, y, ids) in enumerate(pipe.batches()):
        idx = ids.numpy()
        seen.append(idx)
        if not np.array_equal(x.cpu().numpy(), exact[idx]) or not np.array_equal(
            y.cpu().numpy(), labels[idx]
        ):
            raise ValueError("projected features or labels changed")
        if i < 10:
            logits, loss = step(torch, model, opt, x, y)
            params = tuple(model.parameters())
            checks.append(snapshot(logits, loss, *(p.grad for p in params), *params))
    validate_ids(seen, pipe.n, pipe.batch)
    if len(checks) != 11:
        raise ValueError("insufficient updates")
    return hashlib.sha256("".join(checks).encode()).hexdigest()


def trial(pipe, seed, epochs, exact, labels, valid):
    torch = pipe.torch
    evidence = audit(pipe, seed, exact, labels)
    model, opt = model_for(torch, seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    history = []
    total = 0
    target_ms = None
    for epoch in range(epochs):
        guard()
        seen, wait = [], 0
        model.train()
        start = clock()
        source = pipe.batches()
        for i in range((pipe.n + pipe.batch - 1) // pipe.batch):
            before = clock()
            x, y, ids = next(source)
            wait += clock() - before
            seen.append(ids)
            _, loss = step(torch, model, opt, x, y)
            if not epoch and not i:
                torch.cuda.synchronize()
                first_ms = (clock() - start) / 1e6
        if next(source, None) is not None:
            raise ValueError("extra batch")
        torch.cuda.synchronize()
        elapsed = clock() - start
        validate_ids([x.numpy() for x in seen], pipe.n, pipe.batch)
        total += elapsed
        model.eval()
        with torch.inference_mode():
            outputs = model(valid[0])
            value = torch.nn.functional.cross_entropy(outputs, valid[1]).item()
            accuracy = (outputs.argmax(1) == valid[1]).sum().item() / HOLDOUT
        if target_ms is None and accuracy >= TARGET:
            target_ms = total / 1e6
        history.append(
            dict(
                wall_ms=elapsed / 1e6,
                mean_step_ms=elapsed / 1e6 / len(seen),
                next_ms=wait / 1e6,
                last_batch_loss=loss.item(),
                validation_loss=value,
                accuracy=accuracy,
                updates=len(seen),
            )
        )
    guard()
    warm = sum(v["wall_ms"] for v in history[1:])
    return dict(
        route=pipe.route,
        kernel=pipe.kernel,
        history=history,
        first_step_ms=first_ms,
        warm_ms=warm,
        samples_per_s=1000 * pipe.n * (epochs - 1) / warm,
        train_ms_to_target=target_ms,
        audit_sha256=evidence,
        weights_sha256=snapshot(*model.parameters()),
        peak_allocated=torch.cuda.max_memory_allocated(),
    )


def check_matched(rows, routes=ROUTES):
    def identity(row):
        return (
            row["audit_sha256"],
            row["weights_sha256"],
            [
                (v["updates"], v["last_batch_loss"], v["validation_loss"], v["accuracy"])
                for v in row["history"]
            ],
        )

    if set(r["route"] for r in rows) != set(routes) or len(rows) != len(routes):
        raise ValueError("missing or duplicate input backend")
    if any(identity(r) != identity(rows[0]) for r in rows[1:]):
        raise ValueError("mismatched updates, gradient, loss, validation or weights")


def run(torch, axon, args, batch, seed, shift):
    raw, basis, exact, labels = fixture(args.samples, seed)
    n = args.samples
    valid = torch.from_numpy(exact[n:]).cuda(), torch.from_numpy(labels[n:]).cuda()
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(raw[:n]), torch.from_numpy(labels[:n]), torch.arange(n)
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch,
        pin_memory=True,
        num_workers=args.workers,
        multiprocessing_context="spawn" if args.workers else None,
        persistent_workers=bool(args.workers),
        shuffle=False,
    )
    start = clock()
    for _ in loader:
        pass
    startup_ms = (clock() - start) / 1e6
    results = []
    routes = routes_for(args)
    for route in routes[shift:] + routes[:shift]:
        guard()
        torch.cuda.synchronize()
        start = clock()
        pipe = Pipeline(torch, axon, route, loader, raw[:n], basis, labels[:n], batch)
        torch.cuda.synchronize()
        setup = (clock() - start) / 1e6
        row = trial(pipe, seed, args.epochs, exact, labels, valid)
        if route == "axon-resident":
            row["cache_sha256"] = pipe.cache_sha256
        results.append(dict(row, pipeline_prepare_ms=setup))
        del pipe
    check_matched(results, routes)
    return dict(
        seed=seed,
        batch=batch,
        loader_first_pass_ms=startup_ms,
        fixture_sha256=digest(raw, basis, exact, labels),
        runs=results,
    )


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=(0, 2, 4), default=0)
    p.add_argument("--seeds", type=int, choices=range(1, 11))
    p.add_argument(
        "--additional-routes",
        action="store_true",
        default=argparse.SUPPRESS,
        help="also compare direct AXON loader input and an AXON-projected resident cache",
    )
    p.add_argument("--batches", nargs="+", type=int, choices=(32, 128), default=[32, 128])
    p.add_argument("--samples", type=int, default=4099)
    p.add_argument("--epochs", type=int, choices=range(4, 11), default=4)
    args = p.parse_args(argv)
    if args.seeds is None:
        args.seeds = len(routes_for(args))
    if (
        len(set(args.batches)) != len(args.batches)
        or not 10 * max(args.batches) < args.samples <= 32768
    ):
        p.error("distinct batches and at least 10 full steps plus a tail required, max 32768 samples")
    if any(args.samples % b == 0 for b in args.batches):
        p.error("a partial final batch is required")
    return args


def main():
    args = cli()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from inference_warp import idle

    idle()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(var) != "1":
            raise RuntimeError(f"set {var}=1 before launch")
    import axon
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU required")
    device = torch.cuda.get_device_properties(0)
    if str(device.uuid).removeprefix("GPU-").lower() != os.environ["CUDA_VISIBLE_DEVICES"][4:].lower():
        raise RuntimeError("GPU identity changed")
    torch.cuda.set_per_process_memory_fraction(0.2)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    routes = routes_for(args)
    rows = [
        run(torch, axon, args, b, 7731 + i, i % len(routes))
        for b in args.batches
        for i in range(args.seeds)
    ]
    summary = {}
    for b in args.batches:
        groups = [{r["route"]: r for r in x["runs"]} for x in rows if x["batch"] == b]
        summary[str(b)] = {name: median(g[name]["samples_per_s"] for g in groups) for name in routes}
    print(
        json.dumps(
            dict(
                scope="fixed_projection_for_pytorch_cuda_training",
                device=device.name,
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                numpy=np.__version__,
                arguments=vars(args),
                validation_target=TARGET,
                samples_per_s=summary,
                paired=rows,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
