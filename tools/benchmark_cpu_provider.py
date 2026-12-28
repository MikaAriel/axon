"""Measure setup and repeated execution separately in one fresh process per path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns as now

import numpy as np

SHAPES = ((128, 128, 128), (94240, 32, 7), (1148550, 32, 7))


def collect(shape, provider):
    import axon
    m,k,n = shape
    rng = np.random.default_rng(560)
    a,b = [rng.integers(-3, 4, s, dtype='i1').astype('f') for s in ((m,k),(k,n))]
    out = np.empty((m,n), dtype='f')
    out.fill(np.nan)
    t = now()
    if provider == 'numpy':
        op = lambda: np.matmul(a, b, out=out)
        selected = 'numpy'
    else:
        rt=axon.Runtime()
        plan=rt.prepare_matmul(a, b, out, provider=None if provider == 'default' else provider,
                               expected_calls=1000)
        op=plan.execute
        selected=plan.provider
    setup = now()-t
    times=[]
    for i in range(9 if m > 100000 else 33):
        a[0,0] += 1
        t=now()
        y=op()
        times.append(now()-t)
        if i == 0:
            ref = (a.astype('i') @ b.astype('i')).astype('f')
        else:
            ref[0] += b[0]
        if y is not out or not np.array_equal(out,ref):
            raise ValueError('invalid output')
    return dict(shape=shape, provider=provider, selected=selected, setup_ns=setup, first_ns=times[0],
                repeats_ns=times[1:], verified=len(times), steady_ns=median(times[1:]),
                extension=hashlib.sha256(Path(axon.__file__).read_bytes()).hexdigest(),
                affinity=sorted(os.sched_getaffinity(0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', nargs=2)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.run:
        print(json.dumps(collect(SHAPES[int(args.run[0])],args.run[1])))
        return
    if len(os.sched_getaffinity(0)) != 1 or any(os.environ.get(k) != '1' for k in
            ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        parser.error('one CPU, one thread required')
    with args.output.open('x') as f:
        for index in range(len(SHAPES)):
            for provider in ('axon','numpy','openblas','onemkl','auto','default'):
                result=json.loads(subprocess.check_output([sys.executable,'-B',__file__,'--run',
                                                            str(index),provider]))
                print(json.dumps(result), file=f, flush=True)


if __name__=='__main__':
    main()
