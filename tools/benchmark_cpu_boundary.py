"""Single-thread four-way CPU comparison. Run with a CPU-only wheel in an isolated process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from collections import Counter
import resource
from time import perf_counter_ns as clock

SHAPES = {"small": (256, 3, 1), "square": (128, 128, 128),
          "frame": (94240, 7, 32, 7), "large": (1148550, 7, 32, 7)}
MODES = ("numpy", "native", "expr", "bound")
COUNTS = (1, 8, 32, 1000)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(case, bits, mode, calls, fresh, seed, lifecycle=None, counters=False):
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
    expr = (lambda a, b, c: (a @ b) @ c) if chain else (lambda a, b: a @ b)
    runtime_ns = prepare_ns = 0
    if lifecycle in ('hit', 'miss'):
        if mode in ('bound', 'expr'):
            rt = axon.Runtime(device='cpu', profile='off')
            if mode == 'expr':
                other = (lambda a, b, c: a @ b @ c) if chain else (lambda a, b: a @ b)
                warm = rt.prepare(expr if lifecycle == 'hit' else other, *arrays, expected_calls=calls)
                warm(*arrays, out=out)
            else:
                warm = (rt.prepare_chain(arrays, out, expected_calls=calls) if chain else
                        rt.prepare_matmul(x, w, out, expected_calls=calls))
                warm.execute()
            del warm
        elif not chain:
            (np.matmul if mode == 'numpy' else axon.matmul)(x, w, out=out)
    if counters:
        usage = resource.getrusage(resource.RUSAGE_THREAD)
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
        if lifecycle not in ('hit', 'miss'):
            before = clock()
            rt = axon.Runtime(device='cpu', profile='off')
            runtime_ns = clock() - before
        before = clock()
        if mode == 'expr':
            plan = rt.prepare(expr, *arrays, expected_calls=calls)
            prepare_ns = clock() - before
            if chain:
                call = lambda: plan(x, w, z, out=np.empty_like(out) if fresh else out)
            else:
                call = lambda: plan(x, w, out=np.empty_like(out) if fresh else out)
            if not plan.selection.get("direct_cpu"):
                read, written = sum(a.nbytes for a in arrays), out.nbytes
        else:
            plan = (rt.prepare_chain(arrays, out, expected_calls=calls) if chain else
                    rt.prepare_matmul(x, w, out, expected_calls=calls))
            prepare_ns = clock() - before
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
    details = {}
    if lifecycle:
        info = plan.selection if mode == 'expr' else {}
        details['setup'] = dict(state=lifecycle, runtime_init_ns=runtime_ns, prepare_ns=prepare_ns,
                                binding_ns=info.get('binding_ns', 0),
                                descriptor=info.get('descriptor_cache', 'na'))
    if counters:
        end = resource.getrusage(resource.RUSAGE_THREAD)
        details['counters'] = {k: getattr(end, k) - getattr(usage, k)
                               for k in ('ru_minflt', 'ru_majflt', 'ru_nvcsw', 'ru_nivcsw',
                                         'ru_utime', 'ru_stime')}
    return dict(**details, case=case, shape=shape, bits=bits, seed=seed, mode=mode, fresh=fresh,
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
    parser.add_argument('--lifecycle', action='store_true',
                        help='fresh Runtime, reused with descriptor miss and reused with hit')
    separate = parser.add_mutually_exclusive_group()
    separate.add_argument('--probe', action='store_true', help='instrument preparation separately')
    separate.add_argument('--counters', action='store_true', help='collect resource deltas separately')
    opt = parser.parse_args()
    if opt.lifecycle and set(opt.cases) - {'small', 'square'}:
        parser.error('lifecycle comparison supports single matmuls only')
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
        if opt.probe:
            print(json.dumps({**info, "probes": probe_setup(opt.seed)}), file=f)
            return
        for case in opt.cases:
            for bits in opt.bits:
                for n in opt.counts:
                    states = ('fresh', 'miss', 'hit') if opt.lifecycle else (None,)
                    for state in states:
                        modes = list(opt.modes)
                        if opt.lifecycle:
                            # Balance order across paired trials; both wheels see the same order.
                            pos = opt.seed % len(modes)
                            modes = modes[pos:] + modes[:pos]
                        for mode in modes:
                            row = measure(case, bits, mode, n, opt.fresh, opt.seed, state, opt.counters)
                            print(json.dumps({**info, **row}, separators=(',', ':')), file=f, flush=True)


def probe_setup(seed):
    """Separate instrumented runs. Inclusive nested intervals must not be summed."""
    import axon
    import numpy as np
    import _axon_runtime as runtime
    from contextlib import ExitStack
    from unittest.mock import patch

    results = []
    times = Counter()
    # Time the actual assignment into a mutable slot on its own interpreter line.
    import inspect
    lines, first = inspect.getsourcelines(runtime._Execution)
    writes = {first + i for i, line in enumerate(lines) if 'buf[...] = a' in line}
    if not writes:
        raise ValueError('mutable slot initialization changed')
    def trace(frame, event, arg):
        if frame.f_code is not runtime._Execution.__code__:
            return None
        if event == 'line':
            if trace.before:
                times['slot_initialization'] += clock()-trace.before
            trace.before = clock() if frame.f_lineno in writes else 0
        return trace
    trace.before = 0
    def instrument(func, key):
        def call(*args, **kwargs):
            before = clock()
            result = func(*args, **kwargs)
            times[key] += clock()-before
            return result
        return call
    rng = np.random.default_rng(seed)
    product = lambda a, b: a @ b
    other = lambda a, b: a @ b
    with ExitStack() as stack:
        for obj, name, key in (
                (axon.Runtime, '_enable_arena', 'arena'), (axon.Runtime, '_allocate', 'slots'),
                (axon.Runtime, 'prepare_chain', 'chain'), (axon.Runtime, 'constant', 'constant'),
                (axon, '_hardware_profile', 'hardware_profile'), (axon, '_cpu_arena', 'cpu_arena'),
                (axon, '_cpu_context', 'cpu_context'), (axon, 'prepare_matmul', 'plan'),
                (axon, '_bind_expression', 'native_bind'), (axon, 'graph', 'graph'),
                (runtime, '_operands', 'descriptor'), (np, 'copyto', 'constant_copy')):
            if hasattr(obj, name):
                stack.enter_context(patch.object(obj, name, instrument(getattr(obj, name), key)))
        for bits in (32, 64):
            for fixed in (False, True):
                x, w = [rng.integers(-3, 4, a).astype(f'float{bits}') for a in ((256, 3), (3, 1))]
                for i in range(20):
                    for state in ('fresh', 'miss', 'hit'):
                        init = clock()
                        rt = axon.Runtime(device='cpu', profile='off')
                        init = clock()-init
                        kw = dict(constants=(1,) if fixed else (), expected_calls=1000)
                        if state != 'fresh':
                            warm = rt.prepare(product if state == 'hit' else other, x, w, **kw)
                            del warm
                        times.clear()
                        sys.settrace(trace)
                        try:
                            before = clock()
                            plan = rt.prepare(product, x, w, **kw)
                            times['prepare'] = clock() - before
                        finally:
                            sys.settrace(None)
                        times['runtime_init'] = init if state == 'fresh' else 0
                        times['binding'] = plan.selection['binding_ns']
                        if state == 'fresh' and hasattr(rt, '_arena_hardware_ns'):
                            times['hardware_in_arena'] = rt._arena_hardware_ns
                        out = plan(x) if fixed else plan(x, w)
                        if not np.array_equal(out, x @ w):
                            raise ValueError('incorrect diagnostic output')
                        results.append(dict(bits=bits, fixed=fixed, trial=i, state=state,
                                            descriptor=plan.selection['descriptor_cache'], ns=dict(times)))
    return results


if __name__ == '__main__':
    main()
