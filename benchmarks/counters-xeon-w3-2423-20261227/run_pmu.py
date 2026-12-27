"""Run in the benchmark directory on a pinned bare-metal Linux CPU."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import random
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cpu',type=int,required=True)
parser.add_argument('--rounds',type=int,default=8)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--quick',action='store_true')
args = parser.parse_args()
if args.rounds < 2 or args.rounds%2 or args.output.exists(): parser.error('use an even number of rounds and a new output')
virt = subprocess.run(['systemd-detect-virt'],capture_output=True,text=True).stdout.strip()
if virt != 'none':
    sys.exit('Run only on a verified physical host')
os.sched_setaffinity(0,{args.cpu})
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.path[:0]=['build','source/tools']
import numpy as np
import axon
from benchmark_python import inputs, get_environment, get_boot_token, fingerprint

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
env=get_environment(axon,np)
if not env['blas_inspected'] or not env['blas'] or any(x['num_threads']!=1 for x in env['blas']):
    sys.exit('Expected a verified single-threaded NumPy backend')
cpu_dir=Path('/sys/devices/system/cpu')/f'cpu{args.cpu}'
def read(name):
    f=cpu_dir/name
    return f.read_text().strip() if f.exists() else None

cb=ct.CFUNCTYPE(ct.c_int)
bridge=ct.CDLL('./build/pmu.so')
bridge.run_pmu.argtypes=[cb]
bridge.run_pmu.restype=ct.c_char_p
bridge.run_native.argtypes=[ct.c_void_p]*4+[ct.c_int]*5
bridge.run_native.restype=ct.c_int
native={name:ct.CDLL('./build/'+lib+'.so') for name,lib in [('prior_c','prior'),('current_c','libaxon_math')]}
document=dict(schema='axon.bare-metal-pmu.v1',baseline=Path('baseline').read_text().strip(),
        conditions=env,boot_token=get_boot_token(),cpu=args.cpu,
        virtualization=virt,siblings=read('topology/thread_siblings_list'),governor=read('cpufreq/scaling_governor'),
        perf_event_paranoid=int(Path('/proc/sys/kernel/perf_event_paranoid').read_text()),
        kernel_watchdog=int(Path('/proc/sys/kernel/nmi_watchdog').read_text()),
        compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),
        sha256={p:sha(p) for p in ('source.sha256','build/libaxon_math.so','build/prior.so','build/pmu.so',
                                  'pmu.cpp','run_pmu.py','build.sh')},
        seed=1729,rounds=args.rounds,quick=args.quick,workloads=[])
def measure(run, count):
    errors=[]
    @cb
    def loop():
        try:
            run(count)
            return 0
        except BaseException as exc:
            errors.append(exc)
            return -1
    r0=resource.getrusage(resource.RUSAGE_THREAD)
    r=json.loads(bridge.run_pmu(loop))
    r1=resource.getrusage(resource.RUSAGE_THREAD)
    if errors: raise errors[0]
    assert r.pop('status')==0
    for k in ('ru_nvcsw','ru_nivcsw','ru_minflt','ru_majflt'):
        r[k]=getattr(r1,k)-getattr(r0,k)
    if any(r['events'][name]['status'] not in ('counted','multiplexed') for name in ['cycles','instructions']):
        raise RuntimeError('PMU unavailable '+str(r['events']))
    return r

cases=[('short32',32,1,256,3,1,100000), ('short64',64,4,256,3,1,50000),
       ('square',32,1,128,128,128,1536),('tail',32,1,128,128,127,1536),
       ('square64',64,1,128,128,128,768)]
def case(name,bits,batch,m,k,n,count):
    count=min(count,32) if args.quick else count
    a,b,out,ref=inputs(np,SimpleNamespace(batch=batch,rows=m,k=k,cols=n,precision=bits,seed=document['seed']))
    flat_a=a.reshape(m*batch,k)
    flat_out=out.reshape(m*batch,n)
    if batch==1: a,out,ref=a[0],out[0],ref[0]
    entry=dict(name=name,bits=bits,batch=batch,m=m,k=k,n=n,calls=count,kernels={},rounds=[])
    runtime=axon.Runtime(profile='off')
    def numpy_loop(x,y):
        fn=np.matmul
        def execute(q):
            for _ in range(q): fn(x,b,out=y)
        return execute
    def direct(q):
        fn=axon.matmul
        for _ in range(q): fn(a,b,out=out)
    ways={'numpy':numpy_loop(a,out),'direct':direct}
    if batch>1: ways['numpy_flat']=numpy_loop(flat_a,flat_out)
    for method in (['auto','pack_always','pack_snapshot'] if n>1 else ['auto']):
        start=perf_counter_ns()
        plan=runtime.prepare_matmul(a,b,out=out,expected_calls=count,pack_b=None if method=='auto' else method[5:])
        setup=perf_counter_ns()-start
        entry['kernels'][method]=dict(prepare_ns=setup,provider=plan.provider,kernel=plan.kernel)
        def bound(q,p=plan):
            for _ in range(q): p.execute()
        ways[method]=bound
    for method,lib in native.items():
        fn=getattr(lib,f'axon_math_matmul_f{bits}_v1')
        path=getattr(lib,f'axon_math_matmul_path_f{bits}_v1')
        path.restype=ct.c_char_p
        path.argtypes=[ct.c_uint64]*3+[ct.c_uint32]
        entry['kernels'][method]={'kernel':path(batch*m,n,k,0).decode()}
        argv=(fn,a.ctypes.data,b.ctypes.data,out.ctypes.data,batch*m,k,n,bits)
        def work(q,av=argv):
            if bridge.run_native(*av,q): raise RuntimeError('matrix kernel failed')
        ways[method]=work
    for run in ways.values():
        out.fill(np.nan)
        run(3)
        np.testing.assert_array_equal(out,ref)
    rng=random.Random(document['seed'])
    for i in range(args.rounds):
        if i%2==0: order=list(ways);rng.shuffle(order)
        else: order.reverse()
        results={}
        for label in order:
            run=ways[label]
            run(max(count//32,2))
            out.fill(np.nan)
            r=measure(run,count)
            np.testing.assert_array_equal(out,ref)
            results[label]=r
        entry['rounds'].append(results)
    document['workloads'].append(entry)
    print(name,{w:round(median(r[w]['elapsed_ns']/count for r in entry['rounds']),2) for w in ways},flush=True)

for c in cases: case(*c)
document['fingerprint']=fingerprint(document)
with args.output.open('x') as out:
    json.dump(document,out,separators=(',',':'),allow_nan=False)
    out.write('\n')
