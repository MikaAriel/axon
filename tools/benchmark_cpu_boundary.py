"""Single-thread four-way CPU comparison. Run with a CPU-only wheel in an isolated process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter_ns as clock

SHAPES = {"small": (256, 3, 1), "square": (128, 128, 128),
          "frame": (94240, 7, 32, 7), "large": (1148550, 7, 32, 7)}
MODES = ("numpy", "native", "expr", "bound")
COUNTS = (1, 8, 32, 1000)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(case, bits, mode, calls, fresh, seed):
    import axon
    import numpy as np

    shape = SHAPES[case]
    chain = len(shape) == 4
    rng = np.random.default_rng(seed)
    dtype = np.dtype('f' if bits == 32 else 'd')
    arrays = [rng.integers(-3, 4, (m, n), dtype=np.int8).astype(dtype)
              for m, n in zip(shape, shape[1:])]
    x, w = arrays[:2]
    # Bounded integer products permit independent exact i32 reference in either association.
    right = w.astype('i')
    if chain:
        z = arrays[2]
        right = right @ z.astype('i')
    ref = (x.astype('i') @ right).astype(dtype)
    out = np.empty_like(ref)
    out.fill(0)
    setup = clock()
    allocated, read, written = 0, 0, 0
    selection = {}
    if mode in ('numpy', 'native'):
        op = np.matmul if mode == 'numpy' else axon.matmul
        if chain:
            mid = np.empty((x.shape[0], w.shape[1]), dtype)
            def call():
                op(x, w, out=mid)
                return op(mid, z, out=np.empty_like(out) if fresh else out)
        else:
            call = lambda: op(x, w, out=np.empty_like(out) if fresh else out)
    else:
        rt = axon.Runtime(device='cpu', profile='off')
        if mode == 'expr':
            expr = (lambda a, b, c: (a @ b) @ c) if chain else (lambda a, b: a @ b)
            plan = rt.prepare(expr, *arrays, expected_calls=calls)
            if chain:
                call = lambda: plan(x, w, z, out=np.empty_like(out) if fresh else out)
            else:
                call = lambda: plan(x, w, out=np.empty_like(out) if fresh else out)
            if not plan.selection.get("direct_cpu"):
                read, written = sum(a.nbytes for a in arrays), out.nbytes
        else:
            plan = (rt.prepare_chain(arrays, out, expected_calls=calls) if chain else
                    rt.prepare_matmul(x, w, out, expected_calls=calls))
            # A bound plan has fixed output storage. Charge a copy to retain a fresh result.
            call = (lambda: plan.execute().copy()) if fresh else (lambda: plan.execute())
            if fresh:
                written = out.nbytes
        selection = {key: val for key, val in rt.last_selection.items()
                     if key in ('device', 'method', 'reason', 'kernel', 'provider', 'direct_cpu')}
    setup_ns = clock() - setup
    samples = []
    for i in range(calls):
        delta = 1 if i % 2 == 0 else -1
        x[0, 0] += delta
        ref[0] += delta * right[0]
        out[0, 0] = np.nan
        start = clock()
        value = call()
        elapsed = clock() - start
        if not np.array_equal(value, ref) or (value is out) == fresh:
            raise ValueError('wrong value or output identity')
        allocated += int(value is not out)
        del value
        samples.append(elapsed)
    return dict(case=case, shape=shape, bits=bits, seed=seed, mode=mode, fresh=fresh,
                calls=calls, setup_ns=setup_ns, ns=samples, verified=len(samples),
                fresh_outputs=allocated, input_copy_model=read, output_copy_model=written,
                selection=selection, alignment=[a.ctypes.data % 64 for a in (*arrays, out)],
                rss_high_water_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    import axon
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cases', choices=SHAPES, nargs='+', default=list(SHAPES))
    parser.add_argument('--bits', choices=[32, 64], type=int, nargs='+', default=[32, 64])
    parser.add_argument('--modes', choices=MODES, nargs='+', default=list(MODES))
    parser.add_argument('--counts', type=int, nargs='+', default=COUNTS)
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--seed', type=int, default=123)
    opt = parser.parse_args()
    if any(n <= 0 for n in opt.counts):
        parser.error("positive call counts required")
    threads = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    if set(threads.values()) != {'1'} or len(os.sched_getaffinity(0)) != 1:
        parser.error("set one CPU and one thread")
    info = dict(schema=1, extension=sha(axon.__file__), script=sha(__file__),
                runtime=sha(Path(axon.__file__).with_name('_axon_runtime.py')),
                python=platform.python_version(), numpy=np.__version__, threads=threads,
                affinity=list(os.sched_getaffinity(0)), scheduler=os.sched_getscheduler(0))
    with opt.output.open('x') as f:
        for case in opt.cases:
            for bits in opt.bits:
                for n in opt.counts:
                    for mode in opt.modes:
                        row = measure(case, bits, mode, n, opt.fresh, opt.seed)
                        print(json.dumps({**info, **row}, separators=(',', ':')), file=f, flush=True)


if __name__ == '__main__':
    main()
