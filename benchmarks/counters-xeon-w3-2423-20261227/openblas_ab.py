"""Time alternate OpenBLAS code paths on the same CPU. No PMU counters here."""
from pathlib import Path
import os,sys,subprocess,json
from time import perf_counter_ns
from types import SimpleNamespace
if subprocess.run(['systemd-detect-virt'],text=True,capture_output=True).stdout.strip()!='none':
    sys.exit('Bare metal only')
cpu=int(sys.argv[1])
os.sched_setaffinity(0,{cpu})
sys.path.insert(0,'source/tools')
from benchmark_python import inputs, get_boot_token, fingerprint, THREAD_KEYS
if len(sys.argv)==2:
    doc=dict(cpu=cpu,boot_token=get_boot_token(),seed=1729,trials=[])
    for round_id in range(8):
        paths=['SkylakeX','Haswell']
        if round_id%2:paths.reverse()
        for path in paths:
            env=dict(os.environ,OPENBLAS_CORETYPE=path,**dict.fromkeys(THREAD_KEYS,'1'))
            output=subprocess.check_output([sys.executable,'-B',__file__,str(cpu),path],env=env)
            trial=json.loads(output)
            trial['round']=round_id
            doc['trials'].append(trial)
    doc['fingerprint']=fingerprint(doc)
    print(json.dumps(doc,separators=(',',':')))
else:
    import numpy as np
    import threadpoolctl
    lib,=[p for p in threadpoolctl.threadpool_info() if p['user_api']=='blas']
    if lib['architecture']!=sys.argv[2] or lib['num_threads']!=1:
        raise RuntimeError('wrong OpenBLAS selection')
    data=dict(numpy=np.__version__,blas=lib['version'],threads=lib['num_threads'],core=lib['architecture'],tests=[])
    for bits,n,count in [(32,128,1536),(32,127,1536),(64,128,768)]:
        cfg=SimpleNamespace(seed=1729,precision=bits,batch=1,rows=128,k=128,cols=n)
        a,b,out,ref=inputs(np,cfg)
        a,out,ref=a[0],out[0],ref[0]
        def loop(q,fn=np.matmul):
            for _ in range(q): fn(a,b,out=out)
        loop(64)
        out.fill(np.nan)
        t=perf_counter_ns()
        loop(count)
        elapsed=perf_counter_ns()-t
        np.testing.assert_array_equal(out,ref)
        data['tests'].append(dict(bits=bits,m=128,k=128,n=n,calls=count,elapsed_ns=elapsed))
    print(json.dumps(data))
