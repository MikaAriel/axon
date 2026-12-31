"""Native AXIR session, checked NumPy binding, alias and ownership regressions."""
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import axon
from axon_packed import Graph, Op


def rejects(fn, *args):
    try:
        fn(*args)
    except (ValueError, RuntimeError, TypeError):
        return
    raise AssertionError("invalid call accepted")


with tempfile.TemporaryDirectory() as tmp:
    os.environ["XDG_CACHE_HOME"] = tmp
    path = Path(tmp) / "linear.axir"
    rng = np.random.default_rng(1976)
    x = rng.standard_normal((32, 64), dtype=np.float32)
    w = rng.standard_normal((64, 64), dtype=np.float32) * 0.125
    g = Graph(x.shape)
    g.save(path, g.emit(Op.BATCH_MATMUL_T, g.input, g.weight(w)))
    rejects(axon.InferenceSession)
    rejects(axon.load_cpu, path, True)
    rejects(lambda: axon.load_cpu(path, fuse=1))
    rejects(lambda: axon.load_cpu(path, cuda_idle=True))
    rejects(lambda: axon.load_cpu(path, profiles=tmp))
    before = set(Path(tmp).iterdir())
    for fuse in (False, True):
        direct = axon.load_cpu(path, fuse=fuse)
        fixed = json.loads(direct.explain())
        assert fixed["device"] == -1 and "key" not in fixed
        assert fixed["parity_probes"] == (2 if fuse else 0)
        target = np.empty_like(x)
        assert direct.bind(x, target).run() is target
        np.testing.assert_allclose(target, x @ w.T, atol=1e-5, rtol=1e-4)
        rejects(direct.bind, x, x)
        rejects(direct.run, x.T)
        with ThreadPoolExecutor(max_workers=1) as thread:
            thread.submit(rejects, direct.run).result()
    assert set(Path(tmp).iterdir()) == before
    for invalid in ("false", 0, 1, None, [False]):
        rejects(lambda: axon.prepare(path, cuda_idle=invalid))
        rejects(lambda: axon.prepare(path, optimize=invalid))
    rejects(axon.prepare, path, x.T.copy())
    rejects(axon.prepare, path, x.astype(np.float64))
    rejects(axon.prepare, path, x, 0)
    (Path(tmp) / "profiles").mkdir(mode=0o700)
    session = axon.prepare(path, x, profiles=Path(tmp) / "profiles", cpu_threads=2)
    report = json.loads(session.explain())
    assert report["optimize"] and report["cpu_thread_cap"] == 2 and report["engine"]["device"] == -1
    baseline = axon.prepare(path, x, optimize=False, cpu_threads=2, profiles=Path(tmp) / "profiles")
    control = json.loads(baseline.explain())
    assert report["key"] != control["key"]
    assert not any(c["cpu_panel"] for c in control["candidates"])
    session.input_buffer()[:] = x
    y = session.run()
    assert y is session.output_buffer()
    np.testing.assert_allclose(y, x @ w.T, atol=1e-5, rtol=1e-4)
    out = np.empty_like(y)
    assert session.bind(input=x, output=out) is session
    assert session.run() is out
    np.testing.assert_array_equal(out, y)
    for invalid in [x[:, ::-1], x[:-1], x.astype(">f4"), x.view(np.matrix), 42]:
        rejects(session.run, invalid)
    rejects(session.bind, x, x)
    rejects(session.run, out)
    storage = np.ones((33, 64), np.float32)
    rejects(session.bind, storage[:-1], storage[1:])
    out.setflags(write=False)
    rejects(session.run)
    out.setflags(write=True)
    with ThreadPoolExecutor(max_workers=1) as thread:
        thread.submit(rejects, session.run).result()
    x.fill(0)
    assert not session.run().any()
    assert not session.run(x).any()
