"""Compare one-slot AXON and eager PyTorch FP32 services on identical absolute releases.

Both services use a synchronous caller with no backlog. Busy releases are classified at
their scheduled time even when observation has to wait for a preceding result. This is
a diagnostic of the native engine behind the benchmark bridge, not Session qualification.
"""

import argparse
import ctypes as ct
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from pathlib import Path
from threading import Event
from time import perf_counter_ns as clock
from time import sleep

import numpy as np

import compare

SHAPE = (8, 64)
NINPUTS = 32
COPY_BYTES = 256 * 1024
BG_PERIOD = 1_000_000
MIN_BACKGROUND_HZ = 800


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def trace(releases, period, burst):
    # Vary the first input at every burst, including when only one offer can run.
    return tuple((n * period, (n + i) % NINPUTS) for n in range(releases) for i in range(burst))


def trace_id(offers):
    return digest(np.asarray(offers, dtype="<u8").tobytes())


def percentiles(values):
    if not values:
        return None
    v = sorted(values)
    result = {"max": v[-1]}
    for label, q in [("p50", 0.50), ("p95", 0.95), ("p99", 0.99), ("p999", 0.999)]:
        if q != 0.999 or len(v) >= 100_000:
            result[label] = v[math.ceil(q * len(v)) - 1]
    return result


def replay(offers, epoch, deadline, horizon, consume, now=clock, wait=sleep, guard=None, stop=None):
    """One loss slot, absolute arrivals, no retries. Any execution fault aborts the pair."""
    lag = [0] * len(offers)
    latency = [0] * len(offers)
    status = bytearray(len(offers))
    busy_until = 0
    check_at = epoch + 500_000_000
    within = delivered = 0
    for i, (offset, sample) in enumerate(offers):
        due = epoch + offset
        t = now()
        while t < due:
            wait((due - t) / 1e9)
            t = now()
        if stop is not None and stop.is_set():
            raise RuntimeError("paired stream stopped")
        if guard is not None and t >= check_at:
            guard()
            t = now()
            check_at = t + 500_000_000
        lag[i] = t - due
        if due < busy_until:
            status[i] = 1
        elif t >= due + deadline:
            status[i] = 2
        else:
            consume(sample)
            end = now()
            busy_until = end
            latency[delivered] = end - due
            delivered += 1
            within += end <= epoch + horizon
            status[i] = 3 if end >= due + deadline else 4
    busy, expired, late, on_time = (status.count(i) for i in (1, 2, 3, 4))
    require(
        len(offers) == busy + expired + late + on_time and delivered == late + on_time,
        "arrival count mismatch",
    )
    return dict(
        offered=len(offers),
        delivered=delivered,
        within_window=within,
        busy=busy,
        expired=expired,
        late=late,
        on_time=on_time,
        misses=len(offers) - on_time,
        offered_hz=len(offers) * 1e9 / horizon,
        delivered_hz=within * 1e9 / horizon,
        producer_late=sum(t > 0 for t in lag),
        producer_lag_ns=percentiles(lag),
        arrival_to_consume_ns=percentiles(latency[:delivered]),
        outcomes_sha256=digest(status),
    )


def gpu_guard():
    """Check both process lists on the authorized card. Do not touch the other cards."""

    class Process(ct.Structure):
        _fields_ = [
            ("pid", ct.c_uint),
            ("used", ct.c_ulonglong),
            ("instance", ct.c_uint),
            ("compute", ct.c_uint),
        ]

    nv = ct.CDLL("libnvidia-ml.so.1")
    require(nv.nvmlInit_v2() == 0, "NVML unavailable")
    handle = ct.c_void_p()
    try:
        uuid = os.environ["CUDA_VISIBLE_DEVICES"].encode()
        require(nv.nvmlDeviceGetHandleByUUID(uuid, ct.byref(handle)) == 0, "invalid GPU")
        active = ct.c_uint()
        require(
            nv.nvmlDeviceGetDisplayActive(handle, ct.byref(active)) == 0 and not active.value,
            "display active or unknown",
        )
        for query in (
            nv.nvmlDeviceGetComputeRunningProcesses_v3,
            nv.nvmlDeviceGetGraphicsRunningProcesses_v3,
        ):
            procs = (Process * 16)()
            n = ct.c_uint(len(procs))
            require(
                query(handle, ct.byref(n), procs) == 0
                and all(procs[i].pid == os.getpid() for i in range(n.value)),
                "GPU busy or unknown",
            )
    finally:
        nv.nvmlShutdown()


def background_worker(device):
    if device == "cpu":
        src = np.arange(COPY_BYTES, dtype=np.uint8)
        dst = np.empty_like(src)
        return lambda _: np.copyto(dst, src)

    import torch

    stream = torch.cuda.Stream(device=0)
    src = torch.ones(COPY_BYTES, dtype=torch.uint8, pin_memory=True)
    with torch.cuda.stream(stream):
        dst = torch.empty_like(src, device="cuda:0")

    @torch.inference_mode()
    def copy(_):
        with torch.cuda.stream(stream):
            dst.copy_(src, non_blocking=True)
        stream.synchronize()

    return copy


def checked_consumer(run, inputs, refs):
    # Verify full outputs in the same engine before timing. Check the complete host
    # reduction on every timed response as well, including after changing inputs.
    sums = []
    for i in [*range(len(inputs)), 0, 1, 0]:
        y = run(inputs[i])
        require(
            y.dtype == np.float32
            and y.shape == SHAPE
            and np.isfinite(y).all()
            and np.allclose(y, refs[i], atol=compare.ATOL, rtol=compare.RTOL),
            "FP32 reference mismatch",
        )
        value = float(y.sum(dtype=np.float64))
        if len(sums) < len(inputs):
            sums.append(value)
        else:
            require(value == sums[i], "unstable FP32 output")

    def consume(i):
        value = float(run(inputs[i]).sum(dtype=np.float64))
        require(value == sums[i], "stale or changed output")

    return consume


def checked_replay(stop, *args):
    try:
        return replay(*args, stop=stop)
    except BaseException:
        stop.set()
        raise


def paired(args, consumers, copier):
    guard = gpu_guard if args.device == "cuda" else None
    cases = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(copier, 0).result()
        for index, (period_us, burst, load) in enumerate(
            itertools.product(args.period_us, args.burst, args.load)
        ):
            period = period_us * 1000
            horizon = period * args.releases
            foreground = trace(args.releases, period, burst)
            bg = trace(horizon // BG_PERIOD, BG_PERIOD, 1) if load == "background" else ()
            rows = []
            for repeat in range(args.rounds):
                order = list(consumers)
                if (repeat + index) % 2:
                    order.reverse()
                for key in order:
                    if guard is not None:
                        guard()
                    consume = consumers[key]
                    for i in range(args.warmup):
                        consume(i % NINPUTS)
                    stop = Event()
                    start = clock() + 10_000_000
                    future = (
                        pool.submit(checked_replay, stop, bg, start, BG_PERIOD, horizon, copier)
                        if bg
                        else None
                    )
                    try:
                        fg = replay(foreground, start, period, horizon, consume, guard=guard, stop=stop)
                        bulk = future.result() if future else None
                    finally:
                        stop.set()
                    # Prevent the next engine from borrowing the quiet tail of this window.
                    left = start + horizon - clock()
                    if left > 0:
                        sleep(left / 1e9)
                    if guard is not None:
                        guard()
                    rows.append(
                        dict(
                            round=repeat,
                            backend=key,
                            foreground=fg,
                            background=bulk,
                            met_targets=not fg["misses"]
                            and (not bulk or bulk["delivered_hz"] >= MIN_BACKGROUND_HZ),
                        )
                    )
            cases.append(
                dict(
                    period_us=period_us,
                    deadline_us=period_us,
                    burst=burst,
                    load=load,
                    foreground_sha256=trace_id(foreground),
                    background_sha256=trace_id(bg),
                    horizon_ns=horizon,
                    windows=rows,
                )
            )
    return cases


def run(args):
    if args.device == "cuda":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
        from inference_warp import idle

        idle()
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    from metal_bridge import Bridge

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda":
        require(
            torch.cuda.is_available() and torch.cuda.device_count() == 1, "one CUDA device required"
        )
        prop = torch.cuda.get_device_properties(0)
        require(
            "gpu-" + str(prop.uuid).lower().removeprefix("gpu-")
            == os.environ["CUDA_VISIBLE_DEVICES"].lower(),
            "unexpected CUDA device",
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        gpu_guard()
    with tempfile.TemporaryDirectory() as temp, chdir(temp), torch.inference_mode():
        compare.fixture(SHAPE, "mlp")
        rng = np.random.default_rng(compare.SEED)
        inputs = rng.standard_normal((NINPUTS, *SHAPE), dtype=np.float32)
        compare.build("axon", "cpu", torch.from_numpy(inputs[0]), "mlp")
        model = Path("model.axir")
        reference = compare.prepare_torch("eager", "cpu", SHAPE, "mlp")
        refs = [reference(x) for x in inputs]
        eager = compare.prepare_torch("eager", args.device, SHAPE, "mlp")
        with Bridge(args.bridge, model, SHAPE, device=args.device, replay=args.replay) as native:
            consumers = dict(
                eager=checked_consumer(eager, inputs, refs), axon=checked_consumer(native, inputs, refs)
            )
            rows = paired(args, consumers, background_worker(args.device))
        return dict(
            schema="axon.offer-pair.v1",
            device=args.device,
            slots=1,
            hard_rt=False,
            engine="native-bridge",
            replay=args.replay,
            workload="mlp",
            shape=SHAPE,
            torch=str(torch.__version__),
            cuda_build=torch.version.cuda,
            gpu=prop.name if args.device == "cuda" else None,
            axir_sha256=digest(model.read_bytes()),
            inputs_sha256=digest(inputs.tobytes()),
            warmup=args.warmup,
            releases=args.releases,
            rounds=args.rounds,
            copy_kind="h2d" if args.device == "cuda" else "host",
            copy_bytes=COPY_BYTES,
            bg_period_ns=BG_PERIOD,
            min_background_hz=MIN_BACKGROUND_HZ,
            cases=rows,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--replay", action="store_true", help="use AXON CUDA Graph replay")
    parser.add_argument("--releases", type=int, default=48)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument(
        "--period-us", nargs="+", type=int, choices=[1000, 10000], default=[1000, 10000]
    )
    parser.add_argument("--burst", nargs="+", type=int, choices=[1, 2, 4], default=[1, 2, 4])
    parser.add_argument(
        "--load", nargs="+", choices=["solo", "background"], default=["solo", "background"]
    )
    args = parser.parse_args()
    args.bridge = args.bridge.resolve(strict=True)
    if not (1 <= args.releases <= 100_000 and 1 <= args.rounds <= 12 and 1 <= args.warmup <= 4096):
        parser.error("invalid counts")
    if args.replay and args.device != "cuda":
        parser.error("CUDA replay requires --device cuda")
    print(json.dumps(run(args), allow_nan=False))


if __name__ == "__main__":
    main()
