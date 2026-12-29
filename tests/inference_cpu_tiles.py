"""CPU-only integration checks against build-tree and relocated SDK binaries."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from axon_packed import Graph, Op


BIN = Path(sys.argv[1]).resolve()


def exercise(folder):
    rows = 259
    rng = np.random.default_rng(265)
    x = rng.uniform(-1, 1, (rows, 7)).astype("<f4")
    x.tofile(folder / "x")
    w = rng.uniform(-1, 1, (24, 7)).astype("<f4")
    bias = rng.uniform(-1, 1, 24).astype("<f4")
    graph = Graph(x.shape)
    product = graph.emit(Op.BATCH_MATMUL_T, graph.input, graph.weight(w))
    hidden = graph.emit(Op.ADD_BIAS, product, graph.weight(bias))
    out = graph.emit(Op.RELU, hidden)
    graph.save(folder / "model", graph.emit(Op.ADD, hidden, out))
    h = x @ w.T + bias
    expected = h + np.maximum(h, 0)

    def invoke(*args, session=False, reject=False, model="model", device="-1"):
        output = folder / "output"
        output.unlink(missing_ok=True)
        cmd = ([BIN / "axon_infer_session", model, "x", output, "--warmup", "1", "--samples", "4"]
               if session else [BIN / "axon_infer", model, "x", output, "2", "7", device])
        p = subprocess.run([*cmd, *args], cwd=folder, text=True, capture_output=True, timeout=60,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=""))
        if reject:
            assert p.returncode > 0 and not output.exists(), (args, p.stderr)
            return
        assert p.returncode == 0, (args, p.stderr)
        y = np.fromfile(output, "<f4").reshape(expected.shape)
        np.testing.assert_allclose(y, expected, rtol=1e-4, atol=1e-5)
        return json.loads(p.stdout)["explain" if session else "diagnostics"]

    whole = invoke()
    flags = ["--cpu-tile-rows=64", "--fuse-cpu"]
    direct = invoke(*flags)
    plan = direct["backend"]
    assert direct["parity_probes"] == 2 and direct["cpu_tile_rows"] == 64
    assert plan["kind"] == "cpu_tiles" and plan["tail_rows"] == 3
    assert plan["plan"]["packed_weight_bytes"] == w.nbytes
    assert direct["arena_bytes"] < whole["arena_bytes"]
    peak = whole["arena_bytes"] + direct["arena_bytes"]
    assert direct["reference_arena_bytes"] == whole["arena_bytes"]
    assert direct["prepare_arena_bytes"] == peak
    limited = [*flags, "--arena-bytes", str(direct["arena_bytes"])]
    invoke(*limited, reject=True)
    invoke(*limited, "--prepare-arena-bytes", str(peak - 1), reject=True)
    assert invoke(*limited, "--prepare-arena-bytes", str(peak))["prepare_arena_bytes"] == peak
    for options in (["--cpu-threads=2"], ["--cpu-threads=0"], ["--cpu-threads=17"],
                    ["--cpu-tile-rows=0"], ["--cpu-tile-rows=260"], [*flags, "--cpu-threads=5"],
                    [*flags, "--arena-bytes=1"], [*flags, "--payload-sha256=" + "0" * 64]):
        invoke(*options, reject=True)
    invoke(*flags, device="0", reject=True)

    # A constant with the full input shape cannot be reused at offset zero
    # for all tiles. An ordinary transpose changes the independent axis.
    for op in (Op.ADD, Op.TRANSPOSE):
        g = Graph(x.shape)
        node = g.emit(op, g.input, g.weight(x)) if op == Op.ADD else g.emit(op, g.input)
        g.save(folder / "unsupported", node)
        invoke(*flags, model="unsupported", reject=True)

    def session(*args):
        return invoke(*args, session=True)

    cpu = session("--device", "cpu")
    assert not cpu["machine"]["cuda"] and cpu["engine"]["device"] == -1
    assert any(c["cpu_tile_rows"] for c in cpu["candidates"])
    serial = session("--no-cpu-tiles")
    assert not any(c["cpu_tile_rows"] for c in serial["candidates"])
    assert serial["key"] != cpu["key"]
    auto = session("--device", "auto", "--cuda-idle")
    assert auto["auto_device"] and auto["machine"]["cuda_reason"] and auto["excluded"]
    assert auto["key"] != cpu["key"] and auto["engine"]["device"] == -1
    parallel = session("--cpu-threads", "2")
    assert parallel["key"] != cpu["key"] and parallel["cpu_thread_cap"] == 2
    if any(c["cpu_threads"] == 2 for c in parallel["candidates"]):
        checked = invoke(*flags, "--cpu-threads=2")
        assert checked["cpu_threads"] == 2 and checked["parity_probes"] == 2
        assert checked["backend"]["plan"]["packed_weight_bytes"] == w.nbytes
        assert direct["arena_bytes"] < checked["arena_bytes"] <= whole["arena_bytes"]
    for args in (["--device", "cpu", "--cuda-idle"], ["--cuda-idle"],
                 ["--device", "auto", "--cuda-idle", "--require-split"],
                 ["--device", "auto", "--cuda-idle", "--payload-sha256", "0"*64, "--cuda-probes", "x"],
                 ["--cpu-threads", "17"], ["--no-cpu-tiles", "--cpu-threads", "2"],
                 ["--cpu-threads", "2", "--require-key", cpu["key"], "--require-route", cpu["selected"]]):
        invoke(*args, session=True, reject=True)


with tempfile.TemporaryDirectory() as root:
    exercise(Path(root))
