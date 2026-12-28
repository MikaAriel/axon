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


def collect(locations, count, script):
    pairs = []
    for i in range(count):
        trial = {}
        for role in ROLES[::1 if i % 2 == 0 else -1]:
            with TemporaryDirectory() as work:
                log = Path(work)/"measurements"
                cmd = [sys.executable, '-B', str(COLLECTOR), str(log), '--cases', *CASES,
                       '--counts', '1000', '--seed', str(300+i)]
                subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONPATH=str(locations[role])))
                trial[role] = [json.loads(s) for s in log.read_text().splitlines()]
        pairs.append(trial)
    return dict(script=script, pairs=pairs)


def summarize(doc, script):
    pairs = doc['pairs']
    check = boundary.require
    check(doc["script"] == script and 6 <= len(pairs) <= 100 and len(pairs) % 2 == 0,
          "wrong script or pair count")
    stats, builds, affinity = {}, {}, set()
    for i, trial in enumerate(pairs):
        check(tuple(trial) == ROLES[::1 if i % 2 == 0 else -1], 'unbalanced comparison')
        for role, rows in trial.items():
            seen = set()
            for row in rows:
                key = boundary.check(row, role, script)
                name, case, bits, mode, calls, fresh = key
                check(key not in seen and row['seed']==300+i and case in CASES and
                      calls == 1000 and not fresh, "duplicate/invalid comparison")
                seen.add(key)
                identity = (row['extension'], row['runtime'])
                check(builds.setdefault(role, identity) == identity, "mixed wheels")
                affinity.add((row['affinity'][0], row['scheduler'], row['python'], row['numpy']))
                stats.setdefault(key[:4], []).append(boundary.summarize(key, row))
            check(len(seen)==16, 'incomplete comparison')
    check(len(affinity)==1 and builds["base"] != builds["candidate"], "wheel/host mismatch")
    for case in CASES:
        for bits in (32, 64):
            for mode in boundary.MODES:
                a,b = (stats[(role,case,bits,mode)] for role in ROLES)
                result = dict(case=case, bits=bits, mode=mode, pairs=len(a))
                for metric in ('p50_ns','p95_ns','p99_ns','max_ns','setup_ns','total_ns'):
                    x,y = ([row[metric] for row in seq] for seq in (a,b))
                    result.update({f'base_{metric}':median(x), f'candidate_{metric}':median(y),
                                   f'ratio_{metric}':round(median(j/i for i,j in zip(x,y)),6)})
                yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--candidate',type=Path)
    p.add_argument('--pairs',type=int,default=12)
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
        doc=collect(dict(base=args.base, candidate=args.candidate),args.pairs,script)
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
