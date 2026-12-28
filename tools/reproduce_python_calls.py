"""Use CPU wheel in isolation. No GPU or hardware counters. Time each call before checking."""
import os, platform, sys, json, itertools, hashlib, resource, statistics, math
from pathlib import Path
from time import perf_counter_ns
def analyze(doc):
    for c in doc["cases"]:
        for key,samples in c["ns"].items():
            assert len(samples)==6*c['block_size'] and c['verified'][key]==len(samples) and min(samples)>0
            print(c["shape"],key,len(samples),statistics.median(samples),sorted(samples)[math.ceil(.99*len(samples))-1])
if sys.argv[1]=='check':
    for f in sys.argv[2:]:
        analyze(json.loads(Path(f).read_bytes()))
    raise SystemExit
resource.setrlimit(resource.RLIMIT_CPU,(5,6))
import numpy as np
import axon
doc = dict(seed=int(sys.argv[1]),cpu=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),threads={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},policy=os.sched_getscheduler(0),affinity=list(os.sched_getaffinity(0)),python=platform.python_version(),numpy=np.__version__,extension=hashlib.sha256(Path(axon.__file__).read_bytes()).hexdigest(),cases=[])
rng=np.random.default_rng(doc['seed'])
for m,k,n,size in [(256,3,1,400),(128,128,128,80)]:
    x=rng.integers(-3,4,size=(m,k)).astype('f')
    w=rng.integers(-3,4,size=(k,n)).astype('f')
    ref=(x.astype('d')@w.astype('d')).astype('f')
    out=np.empty_like(ref)
    rt=axon.Runtime(device='cpu',profile='off')
    plan=rt.prepare_matmul(x,w,out,expected_calls=6*size)
    fn=rt.prepare(lambda a,b:a@b,x,w,expected_calls=6*size)
    ops={'numpy':lambda:np.matmul(x,w,out=out),'bound':lambda:plan.execute(),'expr':lambda:fn(x,w,out=out)}
    case=dict(shape=[m,k,n],block_size=size,ns={k:[] for k in ops},verified={k:0 for k in ops},orders=[],alignment=[a.ctypes.data%64 for a in (x,w,out)])
    for block,keys in enumerate([tuple(ops),*itertools.permutations(ops)]):
        if block: case['orders'].append(keys)
        for key in keys:
            call=ops[key]
            for j in range(size if block else 20):
                sign=1 if j%2==0 else -1
                x[0,0]+=sign
                ref[0]+=sign*w[0]
                out[0,0]=np.nan
                start=perf_counter_ns()
                value=call()
                ns=perf_counter_ns()-start
                if value is not out or not np.array_equal(out,ref): raise ValueError('wrong output')
                if block:
                    case['ns'][key].append(ns)
                    case['verified'][key]+=1
    doc['cases'].append(case)
analyze(doc)
Path('cpu-'+sys.argv[1]+'.json').write_text(json.dumps(doc))
