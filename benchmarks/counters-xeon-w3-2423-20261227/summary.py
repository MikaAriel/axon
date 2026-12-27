"""Verify and summarize per-call PMU readings without replacing missing counts with zero."""
import json,hashlib,csv,sys
from collections import defaultdict,Counter
from statistics import median
from pathlib import Path
expect=['cycles','instructions','cache-references','cache-misses','L1-dcache-loads','L1-dcache-load-misses']
def count(event):
    if event['status'] not in ('counted','multiplexed'):
        return None
    e=int(event['enabled_ns'])
    r=int(event['running_ns'])
    assert 0<r<=e and (r==e)==(event['status']=='counted')
    return int(event['raw'])*e/r
def metric(row,k):
    x=row['events']
    if k in expect:return count(x[k])
    if k=='ns':return int(row['elapsed_ns'])
    den,num={'IPC':('cycles','instructions'),'L1%':expect[4:6],'generic%':expect[2:4]}[k]
    a,b=count(x[den]),count(x[num])
    return b/a*(1 if k=='IPC' else 100) if a and b is not None else None
def summarize(label,rows,n):
    counts=Counter(e['status'] for row in rows for e in row['events'].values())
    coverage=[int(e['running_ns'])/int(e['enabled_ns']) for row in rows for e in row['events'].values() if e['status'] in ('counted','multiplexed')]
    result=[]
    for key in ['ns','cycles','instructions','IPC','L1-dcache-loads','L1-dcache-load-misses','L1%','cache-references','cache-misses','generic%']:
        values=[metric(row,key) for row in rows]
        v=median(values) if None not in values else None
        result.append('NA' if v is None else format(v/(1 if key in ('IPC','generic%','L1%') else n),'.4f'))
    print(*label,*result,round(min(coverage),5) if coverage else 'NA',dict(counts),sep='\t')
def check(doc):
    sig=doc.pop('fingerprint')
    data=json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    assert sig==hashlib.sha256(data).hexdigest()
    assert doc['virtualization']=='none' and doc['conditions']['allowed_cpus']==[doc['cpu']]
    assert all(x['num_threads']==1 for x in doc['conditions']['blas'])
    assert not doc['quick'] and doc['rounds']>=6 and len(doc['workloads'])==5
    for case in doc['workloads']:
        rounds=case['rounds']
        assert len(rounds)==doc['rounds']
        for i,trial in enumerate(rounds):
            if i%2:assert list(trial)==list(reversed(rounds[i-1]))
            assert {'prior_c','current_c','auto','direct','numpy'}<=trial.keys()==rounds[0].keys()
            for row in trial.values():
                assert set(row['events'])==set(expect) and row['elapsed_ns']>0
                assert all(metric(row,k)>0 for k in ('cycles','instructions'))
        for method in sorted(rounds[0]):
            summarize((case['name'],method),[r[method] for r in rounds],case['calls'])
def frames(path):
    groups=defaultdict(dict)
    for row in csv.DictReader(path.open()):
        key=(row['frame_bytes'],row['workload'],row['round'])
        event=groups[key]
        event.setdefault('elapsed_ns',row['elapsed_ns'])
        assert row['elapsed_ns']==event['elapsed_ns']
        event.setdefault('events',{})[row['event']]=row
        assert int(row['operations'])==524288
    assert len(groups)==48 and all(set(e['events'])==set(expect) for e in groups.values())
    for size in ['1024','8192']:
        for mode in ['heap','pool','local']:
            summarize((size,mode),[groups[size,mode,str(r)] for r in range(8)],524288)
print('case path ns cycles instructions IPC L1loads L1miss L1% cache-ref cache-miss cache% min_coverage status')
check(json.loads(Path(sys.argv[1]).read_bytes()))
if len(sys.argv)>2: frames(Path(sys.argv[2]))
