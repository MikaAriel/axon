#!/usr/bin/env python3
"""Single-threaded Linux CPU frame production, sealed handoff and two matmuls."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing.reduction import recv_handle, send_handle
import os
from pathlib import Path
import random
import resource
from statistics import median
import sys
from time import perf_counter_ns as clock

THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
STAGES = ("source_ns", "metadata_ns", "fill_ns", "pack_and_check_ns", "receive_ns",
          "read_and_check_ns", "compute_ns")
SCHEMA = "axon.cpu.frames"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(doc):
    payload = {k: v for k, v in doc.items() if k != "fingerprint"}
    return digest(json.dumps(payload, sort_keys=True, allow_nan=False).encode())


def weights(np, dtype, seed):
    rng = np.random.default_rng(seed)
    return tuple(rng.integers(-3, 4, shape, dtype="i1").astype(dtype)
                 for shape in ((7, 32), (32, 7)))


@contextmanager
def snapshot(writer, fill, tag, parts):
    """Reference path matching the memory C API's fallocate + pwritev + seals."""
    import numpy as np
    from axon_frames import _finite, _SEALS

    prefix, total = writer._prefix(tag)
    x = np.full(writer.shape, np.nan, writer.dtype)
    fill(x)
    checked = clock()
    _finite(x)
    before = clock()
    fd = os.memfd_create("axon-snapshot", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.posix_fallocate(fd, 0, total)
        allocated = clock()
        require(os.pwritev(fd, [prefix, x], 0) == total, "short frame write")
        copied = clock()
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, _SEALS)
        parts.update(check_ns=before-checked, allocate_ns=allocated-before,
                     pwritev_ns=copied-allocated, seal_ns=clock()-copied)
        del x
        yield fd
    finally:
        os.close(fd)


def identifiers(np, count):
    return np.asarray([f"row{i}" for i in range(count)], dtype="<U64").tobytes()


def _worker(conn, writer, count, seed, calls, tile_rows, profile, compute_tile):
    import axon
    import numpy as np
    with conn:
        start = clock()
        rows = writer.shape[0]
        fixed = identifiers(np, count)
        rt = None if profile == "numpy" else axon.Runtime(device="cpu", profile=profile)
        a, b = weights(np, writer.dtype, seed)
        pool = axon.BufferPool(rows * 7 * writer.dtype.itemsize, 1)
        out = pool.empty(writer.shape, dtype=writer.dtype)
        width = tile_rows or rows
        plans = {}
        if rt is None:
            mid = np.empty((rows, 32), writer.dtype)
            binding = {rows: {"kernel": "matmul", "provider": "numpy", "reason": "control"}}
        else:
            for n in dict.fromkeys((width, rows % width)):
                if n:
                    template = np.zeros((n, 7), dtype=writer.dtype)
                    plans[n] = rt.prepare(lambda x, u, v: (x @ u) @ v, template, a, b,
                                          constants=(1, 2), expected_calls=calls,
                                          **({"tile_rows": compute_tile} if compute_tile else {}))
                    require(plans[n].selection["device"] == "cpu", "wrong execution device")
                    del template
            binding = {
                n: {key: val for key, val in plan.selection["binding"].items()
                    if key in ("kernel", "provider", "reason", "sample_setup_ns", "break_even_calls")}
                for n, plan in plans.items()}
        setup_ns = clock()-start
        # The output pool is shared by protocol, outside the plan domain.
        memory = dict(output_pool_bytes=pool.stats(include_metadata=True)["managed_bytes"])
        if rt is not None:
            memory["plan_peak_bytes"] = rt.memory_stats().get("peak_bytes")
            memory["scratch_bytes"] = sum(p.selection.get("intermediate_bytes", n * 32 * writer.dtype.itemsize)
                                          for n, p in plans.items())
            if compute_tile:
                require(plans[rows].selection["tile_rows"] == compute_tile, "inactive native tile")
        else:
            memory["scratch_bytes"] = mid.nbytes
        conn.send((setup_ns, binding, memory))
        while (block := conn.recv()) is not None:
            # Poison outside measured work. The parent waits for readiness.
            out.fill(np.nan)
            conn.send(True)
            fd = recv_handle(conn)
            received = clock()
            try:
                x = writer.read(fd, tag=block.to_bytes(8, "little") + fixed)
            finally:
                os.close(fd)
            decoded = clock()
            if rt is None:
                np.matmul(x, a, out=mid)
                require(np.matmul(mid, b, out=out) is out, "output was replaced")
            else:
                for offset in range(0, rows, width):
                    frame = x[offset:offset+width]
                    dest = out[offset:offset+width]
                    require(plans[len(frame)](frame, out=dest) is dest, "output was replaced")
            end = clock()
            conn.send((received, decoded, end, digest(x), digest(out),
                       resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            del x
            if rt is not None:
                del frame


def receive(conn):
    if not conn.poll(180):
        raise TimeoutError("CPU frame worker timeout")
    return conn.recv()


@contextmanager
def reader(writer, count, seed, calls, tile, profile, compute_tile=None):
    ctx = mp.get_context("spawn")
    conn, peer = ctx.Pipe()
    proc = ctx.Process(target=_worker, args=(peer, writer, count, seed, calls, tile, profile, compute_tile))
    proc.start()
    peer.close()
    try:
        yield conn, proc.pid, receive(conn)
        conn.send(None)
        proc.join(timeout=10)
        require(proc.exitcode == 0, "worker failed")
    finally:
        conn.close()
        if proc.is_alive():
            proc.terminate()
            proc.join()


def schedule(names, index, seed):
    # Reversing each shuffled order balances the two main routes.
    order = list(names)
    random.Random(seed + index // 2).shuffle(order)
    return order if index % 2 == 0 else order[::-1]


def is_snapshot(name):
    return name in ("snapshot", "numpy") or name.startswith("compute_")


def modes(rows, chunk, compute_tiles):
    if compute_tiles is None:
        return ["snapshot", "direct"] + (["direct_chunked"] if chunk else [])
    require(not chunk and len(set(compute_tiles)) == len(compute_tiles)
            and all(type(n) is int and 0 < n <= rows for n in compute_tiles),
            "compute comparison uses snapshot production and unique tile sizes")
    return ["snapshot"] + [f"compute_{n}" for n in compute_tiles]


def measure(writer, count, seed, block, name, worker):
    import numpy as np
    conn, pid, _ = worker
    conn.send(block)
    require(receive(conn) is True, "worker not ready")
    parts = {}

    def fill(target):
        t = clock()
        np.copyto(target, source)
        parts["fill_ns"] = clock() - t

    start = clock()
    source = np.random.default_rng(seed + block + 1).integers(-3, 4, writer.shape, dtype="i1")
    generated = clock()
    tag = block.to_bytes(8, "little") + identifiers(np, count)
    prepared = clock()
    ctx = (snapshot(writer, fill, tag, parts) if is_snapshot(name)
           else writer.publish(fill, tag=tag))
    with ctx as fd:
        packed = clock()
        send_handle(conn, fd, pid)
        received, decoded, end, data, result, rss = receive(conn)
    return dict(mode=name, block=block, input=data, result=result, source_ns=generated-start,
                metadata_ns=prepared-generated, pack_and_check_ns=packed-prepared-parts["fill_ns"],
                receive_ns=received-packed, read_and_check_ns=decoded-received,
                compute_ns=end-decoded, total_ns=end-start, worker_peak_kib=rss, **parts)


def collect(rows, bits, blocks, seed, tile_rows, profile="off", with_numpy=False, compute_tiles=None):
    os.environ.update({name: "1" for name in THREADS})
    import axon
    import axon_frames
    import _axon_runtime
    import _axon_policy
    import numpy as np
    require(0 < rows <= 1148550 and 0 <= tile_rows < rows and bits in (32, 64)
            and 2 <= blocks <= 4096 and blocks % 2 == 0 and seed >= 0, "invalid parameters")
    writer = axon_frames.FrameWriter((rows, 7), f"float{bits}")
    count = min(2945, math.ceil(rows / 32))
    names = modes(rows, tile_rows, compute_tiles)
    if with_numpy:
        names.append("numpy")
    a, b = weights(np, writer.dtype, seed)
    # The integer reference is associative here. Every partial sum is <=6048.
    product = a.astype("i4") @ b.astype("i4")
    samples = []
    with ExitStack() as stack:
        readers = {name: stack.enter_context(reader(writer, count, seed, blocks + 1,
                                                   tile_rows if name == "direct_chunked" else 0,
                                                   "numpy" if name == "numpy" else profile,
                                                   int(name[8:]) if name.startswith("compute_") else None))
                   for name in names}
        for block in range(blocks + 1):
            source = np.random.default_rng(seed + block + 1).integers(-3, 4, writer.shape, dtype="i1")
            expected = digest((source @ product).astype(writer.dtype))
            data = digest(source.astype(writer.dtype))
            del source
            for name in schedule(names, block-1, seed):
                sample = measure(writer, count, seed, block, name, readers[name])
                require(sample["input"] == data and sample["result"] == expected, "wrong frame")
                samples.append(sample)
    code = [Path(p) for p in (__file__, axon_frames.__file__, _axon_runtime.__file__, _axon_policy.__file__, axon.__file__)]
    math_lib = Path(axon.__file__).with_name("libaxon_math.so")
    if math_lib.is_file():
        code.append(math_lib)
    doc = dict(schema=SCHEMA, revision=1, rows=rows, bits=bits, blocks=blocks, seed=seed,
               tile_rows=tile_rows, ids=count, setup_ns={k: v[2][0] for k, v in readers.items()},
               profile=profile, bindings={k: v[2][1] for k, v in readers.items()},
               producer_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               affinity=sorted(os.sched_getaffinity(0)), threads={k: os.environ[k] for k in THREADS},
               python=sys.version.split()[0], numpy=np.__version__, samples=samples,
               sources={p.name: digest(p.read_bytes()) for p in code})
    if with_numpy:
        doc["with_numpy"] = True
    if compute_tiles is not None:
        doc["compute_tiles"] = compute_tiles
        doc["memory"] = {k: v[2][2] for k, v in readers.items()}
    return dict(doc, fingerprint=fingerprint(doc))


def verify(doc):
    require(doc["schema"] == SCHEMA and doc["revision"] == 1 and
            doc["fingerprint"] == fingerprint(doc), "metadata or fingerprint mismatch")
    blocks, rows = doc["blocks"], doc["samples"]
    names = modes(doc["rows"], doc["tile_rows"], doc.get("compute_tiles"))
    if doc.get("with_numpy"):
        names.append("numpy")
        require(list(doc["bindings"]["numpy"].values()) ==
                [{"kernel": "matmul", "provider": "numpy", "reason": "control"}],
                "missing NumPy control")
    require(0 < doc["rows"] <= 1148550 and doc["bits"] in (32, 64)
            and 0 <= doc["tile_rows"] < doc["rows"] and doc["seed"] >= 0
            and doc["ids"] == min(2945, math.ceil(doc["rows"] / 32))
            and 2 <= blocks <= 4096 and blocks % 2 == 0 and len(rows) == (blocks + 1)*len(names)
            and set(doc["setup_ns"]) == set(names) and doc["threads"] == dict.fromkeys(THREADS, "1"),
            "incomplete measurement")
    require(all(t > 0 for t in doc["setup_ns"].values()) and doc["producer_peak_kib"] > 0
            and {"benchmark_cpu_frames.py", "axon_frames.py", "_axon_runtime.py"} <= doc["sources"].keys()
            and all(len(x) == 64 for x in doc["sources"].values()), "missing provenance")
    for index in range(blocks + 1):
        group = rows[index*len(names):(index+1)*len(names)]
        require([r["mode"] for r in group] == schedule(names, index-1, doc["seed"])
                and all(r["block"] == index for r in group), "unbalanced order")
        for k in ("input", "result"):
            require(len({r[k] for r in group}) == 1 and len(group[0][k]) == 64, "result mismatch")
        for r in group:
            if is_snapshot(r["mode"]):
                require(sum(r[k] for k in ("allocate_ns", "pwritev_ns", "seal_ns", "check_ns"))
                        <= r["pack_and_check_ns"], "snapshot time accounting")
            require(sum(r[k] for k in STAGES) == r["total_ns"] and
                    all(r[k] > 0 for k in STAGES) and r["worker_peak_kib"] > 0, "invalid timing")
    report = {}
    for name in names:
        cold, *warm = [r for r in rows if r["mode"] == name]
        ns = sorted(r["total_ns"] for r in warm)
        stats = {k: median(r[k] for r in warm) for k in (*STAGES, "total_ns")}
        if is_snapshot(name):
            stats.update({k: median(r[k] for r in warm)
                          for k in ("allocate_ns", "pwritev_ns", "seal_ns", "check_ns")})
        report[name] = dict(stats, setup_ns=doc["setup_ns"][name], cold_ns=cold["total_ns"],
                            p95_ns=ns[math.ceil(.95*blocks)-1], p99_ns=ns[math.ceil(.99*blocks)-1],
                            max_ns=max(ns), worker_peak_kib=max(r["worker_peak_kib"] for r in warm),
                            snapshot_copy_bytes=doc["rows"]*7*(doc["bits"]//8) if is_snapshot(name) else 0)
        if "compute_tiles" in doc:
            memory = doc["memory"][name]
            width = int(name[8:]) if name.startswith("compute_") else doc["rows"]
            require(memory["scratch_bytes"] == width*32*(doc["bits"]//8)
                    and memory["output_pool_bytes"] >= doc["rows"]*7*(doc["bits"]//8)
                    and (name == "numpy" or memory["plan_peak_bytes"] >= memory["scratch_bytes"]),
                    "invalid intermediate or accounting")
            kernel = sorted(r["compute_ns"] for r in warm)
            report[name].update(memory, setup_and_all_ns=doc["setup_ns"][name]+cold["total_ns"]+sum(ns),
                                p999_ns=ns[math.ceil(.999*blocks)-1],
                                compute_p95_ns=kernel[math.ceil(.95*blocks)-1],
                                compute_p99_ns=kernel[math.ceil(.99*blocks)-1],
                                compute_max_ns=kernel[-1], deadline_ns=250000000,
                                misses=sum(t>250000000 for t in ns))
        report[name]["reduction_pct"] = 100*(1-stats["total_ns"]/report["snapshot"]["total_ns"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--with-numpy", action="store_true", help="include paired snapshot with NumPy out=")
    parser.add_argument("--profile", choices=("off", "auto"), default="off")
    parser.add_argument("--rows", type=int, default=94240)
    parser.add_argument("--bits", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--seed", type=int, default=13581)
    parser.add_argument("--tile-rows", type=int, default=0, help="add a separate direct chunked control")
    parser.add_argument("--compute-tiles", nargs="*", type=int,
                        help="compare native compute tiles with full computation, all using snapshot")
    args = parser.parse_args()
    if args.verify:
        doc = json.loads(args.file.read_bytes())
    else:
        require(not args.file.exists(), "output exists")
        doc = collect(args.rows, args.bits, args.blocks, args.seed, args.tile_rows, args.profile,
                      args.with_numpy, args.compute_tiles)
    report = verify(doc)
    if not args.verify:
        with args.file.open("x") as file:
            json.dump(doc, file, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
