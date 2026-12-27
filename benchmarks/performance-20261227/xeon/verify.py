"""Recompute and check the isolated Xeon trial from the AXON workspace."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[2]/'tools'))
from batch_regression import parse, ORDERS, SIZES

def require(b):
    if not b: raise ValueError('Unexpected records')

def rows(name):
    with (root/name).open() as f: return list(csv.DictReader(f))

trials=[parse(p.read_text(),3,9)[1] for p in sorted(root.glob('batch-*.csv'))]
require(len(trials)==5)
with (root/'order-summary.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['jobs','order','processes','timed_per_process','median_ns','pair_ratio_vs_ordered'])
    for n in SIZES:
        for order in ORDERS:
            w.writerow([n, order, len(trials), 9, median(t[n,order] for t in trials),
                        round(median(t[n,order]/t[n,'ordered'] for t in trials),6)])
print("4097/4096 shuffled",median(t[4097,'shuffled']/t[4096,'shuffled'] for t in trials))

wide=defaultdict(dict)
for r in rows('wide.csv'):
    k=(int(r["bits"]),int(r["m"]),int(r["n"]),int(r["k"]),r["comparison"])
    key = int(r["pair"]), r["mode"]
    require(key not in wide[k] and int(r["ns"]) > 0)
    require(r["path"]==('avx2_fma' if r['mode']=='baseline' else r['comparison']))
    wide[k][key]=int(r['ns'])
require(len(wide)==42 and all(len(v)==80 for v in wide.values()))
with (root/'wide-summary.csv').open('w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['bits','m','n','k','comparison','pairs','baseline_ns','trial_ns','paired_baseline_over_trial'])
    for k,v in sorted(wide.items()):
        paired=[v[p,'baseline']/v[p,'trial'] for p in range(40)]
        row=[*k,len(paired),*[median(v[p,mode] for p in range(40)) for mode in ['baseline','trial']],round(median(paired),6)]
        writer.writerow(row)
        if k[1]==k[2]==k[3]==128: print(*row)

chase=rows('chase.csv')
require(len(chase)==100)
require({(int(r['working_set_bytes']),int(r['stride_bytes']),r['order']) for r in chase}
        == {(2**a,2**b,order) for a in range(11,21) for b in range(3,8) for order in ('shuffled','linear')})
for r in chase:
    require(int(r['accesses'])==262144 and int(r['working_set_bytes'])==int(r['nodes'])*int(r['stride_bytes']))
    require(abs(int(r['elapsed_ns'])/262144-float(r['ns_per_access'])) < 1e-7)
for name in ('denied-cpu.csv','denied-l1d.csv'):
    events=rows(name)
    require(len(events)==2 and all(r['status']=='denied' and r['errno']=='13' and not r['raw'] and not r['scaled'] for r in events))

events=rows('counters.csv')
require(len(events)==192)
trials=defaultdict(dict)
for e in events:
    trial=(int(e['round']),e['workload'],int(e['columns']),e['group'])
    require(e['event'] not in trials[trial])
    require(e['scope']=='user_thread' and e['status'] in ('counted','multiplexed') and int(e['errno'])==0)
    require(0 < int(e['running_ns']) <= int(e['enabled_ns']) and int(e['raw'])>=0)
    require(abs(float(e['scaled']) - int(e['raw'])*int(e['enabled_ns'])/int(e['running_ns']))<1e-4)
    require(int(e["checksum"])==int(e["operations"])*int(e['columns']))
    trials[trial][e['event']]=e
require(set(trials)=={(r,op+'_f'+bits,n,pair) for r in (1,2,3) for bits in ('32','64')
                    for op, sizes in (('gemv',(31,32,33,64)),('gemm',(37,127,128,129))) for n in sizes for pair in ('cpu','l1d')})
totals=defaultdict(list)
for (r,name,n,group),records in trials.items():
    keys=('cycles','instructions') if group=='cpu' else ('L1-dcache-loads','L1-dcache-load-misses')
    require(set(records)==set(keys))
    a,b=(records[k] for k in keys)
    require(all(a[k]==b[k] for k in ('iterations','operations','kernel','enabled_ns','running_ns','elapsed_ns','checksum')))
    count=int(a['operations'])
    require(count==int(a['iterations'])==(20000 if name.startswith('gemv') else 500))
    require(int(a['raw'])>0)
    totals[name,n,group,a['kernel']].append((int(a['elapsed_ns'])/count,float(a['scaled'])/count,
                float(b['scaled'])/count,int(b['raw'])/int(a['raw']),int(a['running_ns'])/int(a['enabled_ns'])))
with (root/'counter-summary.csv').open('w',newline='') as f:
    wr=csv.writer(f,lineterminator='\n')
    wr.writerow(['workload','columns','group','kernel','rounds','ns_per_op','cycles_or_accesses_per_op',
                 'instructions_or_misses_per_op','ipc_or_miss_fraction','min_running_fraction'])
    for k,vals in sorted(totals.items()):
        require(len(vals)==3)
        wr.writerow([*k,len(vals),*(round(median(v[i] for v in vals),8) for i in range(4)),
                        round(min(v[-1] for v in vals),8)])
print("verified paired PMU event rows",len(events))
