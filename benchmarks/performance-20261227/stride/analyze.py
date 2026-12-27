"""Check every trial and summarize paired time savings per independent process."""
from collections import defaultdict
from pathlib import Path
from statistics import median
from hashlib import sha256
import csv

base = Path(__file__).resolve().parent

def check(flag):
    if not flag: raise ValueError("Input does not match the balanced experiment")

series = defaultdict(lambda: defaultdict(list))
neighbors = defaultdict(lambda: defaultdict(list))
seeds = [1701,8902,65523,9194,38761,22342]
digests = {name:h for h,name in (r.split() for r in (base/'raw.sha256').read_text().splitlines())}
expected = {(n,0) for n in (128,129,132,136,144,160,192,256)} | {(136,1)}
for seed in seeds:
    path = base/f'stride-{seed}.csv'
    check(sha256(path.read_bytes()).hexdigest()==digests[path.name])
    blocks = defaultdict(list)
    for item in csv.DictReader(path.open()):
        row={k:int(v) if k not in ('requested','kernel','role') else v for k,v in item.items()}
        check(row['seed']==seed and row['cpu']==3 and row['kernel']=='avx2_fma' and
              row['requested'] in ('auto','avx2') and row['calls']==12 and row['verified']==1)
        check(row['offset_bytes']==(0,64,448)[row['round']%3] and row['elapsed_ns']>0)
        blocks[row['round'],row['block']].append(row)
    check(len(blocks)==12*22)
    for r in range(12):
        seen=set()
        for b in range(22):
            rows=blocks[r,b]
            check([v['position'] for v in rows]==list(range(len(rows))))
            mode = rows[0]['requested']
            if len(rows)==1:
                a=rows[0]
                check(a['role']=='neighbor' and a['n'] in (127,129) and a['ldb']==a['n'] and not a['copy'])
                neighbors[mode,a['n']][seed].append(a['elapsed_ns']/12000)
                seen.add((mode,a['n'],a['ldb'],a['copy']))
                continue
            check(len(rows)==2)
            first,second = rows
            a,c = (first,second) if first['role']=='control' else (second,first)
            check(a['role']=='control' and c['role']=='candidate' and a['n']==c['n']==a['ldb']==128
                  and not a['copy'] and a['requested']==c['requested'])
            check((c['ldb'],c['copy']) in expected)
            seen.add((mode,128,c['ldb'],c['copy']))
            series[mode,c['ldb'],c['copy']][seed].append(
                (a['elapsed_ns']/12000,c['elapsed_ns']/12000,
                 100*(1-c['elapsed_ns']/a['elapsed_ns']),a['position'],a['offset_bytes']))
        check(len(seen)==22)

header=['mode','ldb','copy','pairs','control_us','candidate_us','saving_pct',
        'process_min_pct','process_max_pct','positive_processes','wins','AB_saving_pct','BA_saving_pct',
        'offset0_saving_pct','offset64_saving_pct','offset448_saving_pct']
with (base/'summary.csv').open('w',newline='') as f,(base/'processes.csv').open('w',newline='') as g:
    summary = csv.writer(f,lineterminator='\n')
    proc = csv.writer(g,lineterminator='\n')
    summary.writerow(header)
    proc.writerow(['seed','mode','ldb','copy','control_us','candidate_us','saving_pct'])
    for key,samples in sorted(series.items()):
        controls,tests,effects=[],[],[]
        for seed in seeds:
            records=samples[seed]
            check(len(records)==12)
            for offset in (0,64,448):
                for pos in (0,1):
                    check(sum(1 for x in records if x[4]==offset and x[3]==pos)==2)
            controls.append(median(x[0] for x in records))
            tests.append(median(x[1] for x in records))
            effects.append(median(x[2] for x in records))
            proc.writerow([seed,*key,*(round(v,6) for v in (controls[-1],tests[-1],effects[-1]))])
        groups = [median(median(x[2] for x in sample if x[i]==val) for sample in samples.values())
                  for i,val in [(3,0),(3,1),(4,0),(4,64),(4,448)]]
        metrics=[median(controls),median(tests),median(effects),min(effects),max(effects),
                sum(x>0 for x in effects),sum(x[2]>0 for ss in samples.values() for x in ss),*groups]
        summary.writerow([*key,72,*(round(v,6) for v in metrics)])
with (base/'packed.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['mode','n','processes','groups_per_process','median_us','min_process_us','max_process_us'])
    for mode in ('auto','avx2'):
        for n in (127,128,129):
            packed = neighbors[mode,n] if n!=128 else {k:[x[0] for x in v] for k,v in series[mode,128,0].items()}
            m=[median(packed[seed]) for seed in seeds]
            w.writerow([mode,n,len(seeds),12,*(round(v,6) for v in (median(m),min(m),max(m)))])
print('Validated 2880 groups x 12 timed calls, 1296 control / candidate pairs and 288 neighbors.')
