"""Pair two CPU wheel installations on one logical CPU, alternating process order."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import verify_cpu_boundary as boundary

ROLES = ('base', 'candidate')
CASES = ('small', 'square')
COLLECTOR = Path(__file__).with_name("benchmark_cpu_boundary.py")


def collect(locations, count, script, lifecycle=False, seed=300):
    pairs = []
    for i in range(count):
        trial = {}
        for role in ROLES[::1 if i % 2 == 0 else -1]:
            with TemporaryDirectory() as work:
                log = Path(work)/"measurements"
                cmd = [sys.executable, '-B', str(COLLECTOR), str(log), '--cases', *CASES,
                       '--seed', str(seed+i)]
                cmd.extend(['--lifecycle'] if lifecycle else ['--counts', '1000'])
                subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONPATH=str(locations[role])))
                trial[role] = [json.loads(s) for s in log.read_text().splitlines()]
        pairs.append(trial)
    result = dict(script=script, pairs=pairs)
    if lifecycle:
        result.update(lifecycle=True, seed=seed, deadline_ns={'small': 10000, 'square': 500000})
    return result


def summarize(doc, script):
    pairs = doc['pairs']
    check = boundary.require
    check(doc["script"] == script and 6 <= len(pairs) <= 100 and len(pairs) % 2 == 0,
          "wrong script or pair count")
    stats, builds, affinity = {}, {}, set()
    extended = doc.get('lifecycle', False)
    if extended:
        check(doc['deadline_ns'] == {'small': 10000, 'square': 500000}, 'invalid synthetic deadline')
    for i, trial in enumerate(pairs):
        check(tuple(trial) == ROLES[::1 if i % 2 == 0 else -1], 'unbalanced comparison')
        for role, rows in trial.items():
            seen = set()
            for row in rows:
                record = row.copy()
                setup = record.pop('setup') if extended else {}
                key = boundary.check(record, role, script, direct_base=extended)
                name, case, bits, mode, calls, fresh = key
                state = setup.get('state', '')
                if extended:
                    check(state in ('fresh', 'miss', 'hit') and
                          set(setup) == {'state','runtime_init_ns','binding_ns','prepare_ns','descriptor'},
                          "missing preparation metric")
                    init, prepare, bind = (setup[k] for k in ('runtime_init_ns','prepare_ns','binding_ns'))
                    check(all(type(t) is int and t >= 0 for t in (init,prepare,bind))
                          and init + prepare <= row['setup_ns'] and bind <= prepare
                          and (init > 0) == (state == 'fresh' and mode in ('expr', 'bound'))
                          and (prepare > 0) == (mode in ('expr', 'bound'))
                          and (bind > 0) == (mode == 'expr')
                          and setup['descriptor'] == (('hit' if state == 'hit' else 'miss')
                                                       if mode == 'expr' else 'na'),
                          'wrong runtime, descriptor, or binding state')
                check((key,state) not in seen and row['seed']==doc.get('seed',300)+i and case in CASES
                      and (extended or calls == 1000) and not fresh, "duplicate/invalid comparison")
                seen.add((key,state))
                identity = (row['extension'], row['runtime'])
                check(builds.setdefault(role, identity) == identity, "mixed wheels")
                affinity.add((row['affinity'][0], row['scheduler'], row['python'], row['numpy']))
                sample = boundary.summarize(key, row)
                if extended:
                    deadline = doc['deadline_ns'][case]
                    sample.update(setup, misses=sum(t>deadline for t in row['ns']))
                stats.setdefault((*key[:4],state,calls), []).append(sample)
            check(len(seen)==(192 if extended else 16), 'incomplete comparison')
    check(len(affinity)==1 and builds["base"] != builds["candidate"], "wheel/host mismatch")
    for case in CASES:
        for bits in (32, 64):
            for mode in boundary.MODES:
                for state in (('fresh', 'miss', 'hit') if extended else ('',)):
                    for calls in (boundary.CALLS if extended else (1000,)):
                        a, b = (stats[(role,case,bits,mode,state,calls)] for role in ROLES)
                        result = dict(case=case, bits=bits, mode=mode, pairs=len(a))
                        metrics = ['p50_ns','p95_ns','p99_ns','max_ns','setup_ns','total_ns']
                        if extended:
                            result.update(state=state, calls=calls, samples=calls*len(a),
                                          deadline_ns=doc['deadline_ns'][case])
                            metrics += ['runtime_init_ns','prepare_ns','binding_ns','p999_ns']
                            for role, samples in zip(ROLES, (a, b)):
                                result[role+'_misses'] = sum(r['misses'] for r in samples)
                                result[role+'_worst_ns'] = max(r['max_ns'] for r in samples)
                                ref = stats[(role,case,bits,'numpy',state,calls)]
                                result[role+'_vs_numpy_total'] = round(median(
                                    x['total_ns']/y['total_ns'] for x,y in zip(samples,ref)),6)
                        for metric in metrics:
                            x,y = ([row[metric] for row in seq] for seq in (a,b))
                            ratio = round(median(j/i for i,j in zip(x,y)),6) if min(x)>0 else ''
                            result.update({f'base_{metric}':median(x), f'candidate_{metric}':median(y),
                                           f'ratio_{metric}':ratio})
                        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--pairs',type=int,default=12)
    p.add_argument('--lifecycle',action='store_true')
    p.add_argument('--seed',type=int,default=300)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    script=sha256(COLLECTOR.read_bytes()).hexdigest()
    table=args.file.with_suffix('.csv')
    if args.check:
        doc=json.loads(gzip.decompress(args.file.read_bytes()))
    else:
        if not args.base or not args.candidate or args.file.exists() or table.exists():
            p.error('supply two installations and a new output file')
        if args.pairs%2 or not 6 <= args.pairs <= 100:
            p.error('use an even count from 6 through 100')
        if args.seed < 0 or (args.seed != 300 and not args.lifecycle):
            p.error('custom non-negative seed requires --lifecycle')
        doc=collect(dict(base=args.base, candidate=args.candidate),args.pairs,script,
                    args.lifecycle,args.seed)
    rows=list(summarize(doc,script))
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    if args.check:
        boundary.require(table.read_bytes()==buf.getvalue().encode(), 'paired CSV changed')
    else:
        args.file.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':')).encode(),mtime=0))
        table.write_bytes(buf.getvalue().encode())


if __name__=='__main__':
    main()
