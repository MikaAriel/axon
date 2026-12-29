"""Build a small synthetic model and check native outputs, without a driver."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def make(folder):
    from axon_packed import Graph, Op

    folder.mkdir(exist_ok=False)
    rows, width = 8192, 12
    rng = np.random.default_rng(972)
    w = rng.standard_normal((width, width), dtype=np.float32) / np.float32(4)
    bias = rng.uniform(-.2, .2, size=width).astype("<f4")
    x = rng.standard_normal((rows, width), dtype=np.float32)
    graph = Graph(x.shape)
    h = graph.emit(Op.BATCH_MATMUL_T, graph.input, graph.weight(w))
    h = graph.emit(Op.ADD_BIAS, h, graph.weight(bias))
    h = graph.emit(Op.SILU, h)
    h = graph.emit(Op.RESHAPE, h, batches=width // 2)
    h = graph.emit(Op.LAYER_NORM, h)
    graph.save(folder / "demo.axir", graph.emit(Op.GROUP_SUM, h, batches=2))

    def reference(a):
        b = a.astype(np.float64) @ w.astype(np.float64).T + bias
        b = (b / (1 + np.exp(-b))).reshape(rows, 2, -1)
        d = b - b.mean(axis=2, keepdims=True)
        return (d / np.sqrt((d*d).mean(axis=2, keepdims=True) + 1e-5)).sum(axis=1).astype("<f4")

    index = np.arange(x.size).reshape(x.shape)
    probes = [reference(((37*index + 13*p) % 101 - 50) / 64) for p in (0, 1)]
    np.stack(probes).tofile(folder / "probes.f32")
    x.tofile(folder / "input.f32")
    reference(x).tofile(folder / "expected.f32")
    model = (folder / "demo.axir").read_bytes()
    digest = hashlib.sha256(model[64:]).digest()
    if digest != model[32:64]:
        raise ValueError("fixture checksum mismatch")
    print(digest.hex())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", type=Path, nargs="+")
    args = parser.parse_args()
    if args.check:
        expected = np.fromfile(args.folder / "expected.f32", "<f4")
        for path in args.check:
            data = np.fromfile(path, "<f4")
            if path.stat().st_size != expected.nbytes or not np.isfinite(data).all():
                raise ValueError(f"invalid output {path}")
            np.testing.assert_allclose(data, expected, atol=1e-5, rtol=1e-4)
            print(path, "max absolute error", float(np.abs(data-expected).max()))
    else:
        make(args.folder)


if __name__ == "__main__":
    main()
