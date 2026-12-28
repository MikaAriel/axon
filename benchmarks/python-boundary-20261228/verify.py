"""Offline verification and CSV generation. Standard library only, no device access."""
import argparse
import csv
import gzip
from hashlib import sha256
import io
import itertools
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOOLS = ROOT / 'tools'
sys.path.insert(0, str(TOOLS))
import benchmark_cpu_frames as frames
import diagnose_python_dispatch as dispatch
import paired_cpu_calls as paired
import verify_cpu_boundary as boundary

check = boundary.require
EXT = {
    'base': '8c9d918ab4c652bb17d2cea9f3ed2af9c2d11217655426ef17609e78ff345142',
    'candidate': '2bf315975317bff0dbc2838b6af0e24aea1df074cce9c7c8922be58645aafa0e',
}
DUAL = {
    'base': '7bc8758dc231b7329446110d21418f74ad4b2d5ea1c18602b028079314e16da4',
    'candidate': '1cb02d36289d9b0d1274b512fc78c62adb6f64e45665533f5fa7a2f1065b0122',
}
FINAL = 'f3af9dc409cc02bd2f875077d586978deaf79f6e1c4faba3194f4b39c19863ef'
FINAL_DUAL = 'c3d83f3b28bb8d9e468110c00e53ef9dd567564de5d1ed1fcf3f5b07eb1ee13a'
OLD_FRAMES = '7a936188e60050a7231353ad1a906f72401d7f54f67c4cad3fc5faf6c98a4017'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=boundary.unique)


def stats(samples):
    ns = sorted(samples)
    n = len(ns)
    check(n and all(type(t) is int and t > 0 for t in ns), "invalid durations")
    return dict(calls=n, p50_ns=median(ns), p95_ns=ns[math.ceil(n*.95)-1],
                p99_ns=ns[math.ceil(n*.99)-1], max_ns=ns[-1])


def exact():
    for role in ('original', *EXT, 'final'):
        samples = {}
        for seed in (123, 456):
            d = load(HERE / 'exact' / f'{role}-{seed}.json')
            binary = FINAL if role == 'final' else EXT['base' if role == 'original' else role]
            check(d['extension'] == binary
                  and d['seed'] == seed and d['policy'] == 5 and d['affinity'] == [24]
                  and d['threads'] == dict.fromkeys(frames.THREADS, '1') and len(d['cases']) == 2,
                  'wrong original environment')
            for c, shape, size in zip(d['cases'], ([256, 3, 1], [128]*3), (400, 80)):
                names = ('numpy', 'bound', 'expr')
                check(c['shape'] == shape and c['block_size'] == size and
                      list(map(tuple, c['orders'])) == list(itertools.permutations(names)),
                      'unbalanced original')
                for mode in names:
                    ns = c['ns'][mode]
                    check(len(ns) == c['verified'][mode] == 6*size, 'incomplete original')
                    samples.setdefault((*shape, mode), []).extend(ns)
        for (m, k, n, mode), ns in samples.items():
            yield dict(role=role, m=m, k=k, n=n, mode=mode, **stats(ns))


def diagnostics():
    for role, suffix in (('base', 'base'), ('candidate', 'release'), ('final', 'final')):
        doc = load(HERE / 'dispatch' / f'dispatch-{suffix}.json')
        check(doc['extension'] == (FINAL if role == 'final' else EXT[role]) and doc['cpus'] == [25]
              and doc['collector'] == digest(TOOLS / 'diagnose_python_dispatch.py')
              and doc['probe_source'] == digest(TOOLS / 'diagnose_python_dispatch.cpp'),
              'wrong dispatch probe')
        for row in dispatch.verify(doc):
            for metric, items in row.items():
                if type(items) is dict:
                    for key, value in items.items():
                        yield dict(role=role, shape='x'.join(map(str, row['shape'])),
                                   dtype=row['dtype'], metric=metric, key=key, value=value)


def providers():
    shapes = ((128, 128, 128), (94240, 32, 7), (1148550, 32, 7))
    names = ('axon', 'numpy', 'openblas', 'onemkl', 'auto', 'default')
    for role, name in (('base', 'base'), ('candidate', 'final')):
        raw = (HERE / 'providers' / (name + '.jsonl')).read_text().splitlines()
        values = {}
        check(len(raw) == len(shapes)*len(names), 'provider coverage')
        for line, (shape, requested) in zip(raw, itertools.product(shapes, names)):
            r = json.loads(line, object_pairs_hook=boundary.unique)
            ns = r['repeats_ns']
            check(tuple(r['shape']) == shape and r['provider'] == requested and
                  r['affinity'] == [22] and r['extension'] == DUAL[role] and
                  r['verified'] == len(ns)+1 == (9 if shape[0] > 100000 else 33) and
                  r['steady_ns'] == median(ns) and min(r['setup_ns'], r['first_ns']) > 0,
                  'invalid provider run')
            values[shape, requested] = r
        for (shape, requested), r in values.items():
            base = values[shape, 'numpy']
            delta = r['setup_ns'] + r['first_ns'] - base['setup_ns'] - base['first_ns']
            saving = base['steady_ns'] - r['steady_ns']
            cross = max(1, int(delta // saving) + 2) if saving > 0 else ''
            yield dict(role=role, m=shape[0], k=shape[1], n=shape[2], requested=requested,
                       selected=r['selected'], setup_ns=r['setup_ns'], first_ns=r['first_ns'],
                       **stats(r['repeats_ns']), estimated_crossover_vs_numpy=cross)


def end_to_end():
    signatures = {}
    files = sorted((HERE / 'frames').glob('*.json'))
    check(len(files) == 34, 'missing frame trials')
    for path in files:
        doc = load(path)
        parts = path.stem.split('-')
        role = 'base' if 'base' in parts else 'candidate'
        wheel = parts[0] == 'serial' or 'wheel' in parts
        control = parts[0] in ('matched', 'final')
        binary = (EXT if wheel else DUAL)[role]
        if parts[0] == 'final':
            role = 'final'
            binary = FINAL if wheel else FINAL_DUAL
        src = doc['sources']
        check(src['axon.cpython-312-x86_64-linux-gnu.so'] == binary
              and src['axon_frames.py'] == digest(ROOT / 'python/axon_frames.py')
              and src['benchmark_cpu_frames.py'] == (digest(TOOLS / 'benchmark_cpu_frames.py')
                                                      if control else OLD_FRAMES)
              and doc.get('with_numpy', False) == control
              and doc['affinity'] == ([23] if parts[0] == 'serial' else [22]),
              f'wrong frame producer or binary {path.name}')
        for r in doc['samples']:
            key = (doc['rows'], doc['bits'], doc['seed'], r['block'])
            hashes = (r['input'], r['result'])
            check(signatures.setdefault(key, hashes) == hashes, 'different frame data or results')
        for mode, metrics in frames.verify(doc).items():
            binding = next(iter(doc['bindings'][mode].values()))
            elapsed = sum(r['total_ns'] for r in doc['samples'] if r['mode'] == mode)
            yield dict(run=path.stem, role=role, mode=mode, profile=doc['profile'],
                       rows=doc['rows'], bits=doc['bits'], blocks=doc['blocks'],
                       provider=binding['provider'], kernel=binding['kernel'],
                       setup_and_all_ns=elapsed+doc['setup_ns'][mode],
                       producer_peak_kib=doc['producer_peak_kib'], **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='write tables to a new directory for comparison')
    args = parser.parse_args()
    if args.output:
        args.output.mkdir()
    else:
        for line in (HERE / 'SHA256SUMS').read_text().splitlines():
            expected, path = line.split('  ', 1)
            check(digest(HERE / path) == expected, f'checksum mismatch {path}')
    tests = load(HERE / 'tests.json')
    check(len(tests['ctest']) == 105 and all(t['status'] == 'passed' for t in tests['ctest']),
          'wrong CTest report')
    for suite, totals in (('installed', (192, 33)), ('asan_ubsan', (28, 4))):
        check(tuple(sum(row[k] for row in tests[suite]) for k in ('passed', 'skipped')) == totals
              and all(r['passed'] + r['skipped'] == r['total'] for r in tests[suite]),
              'wrong Python report')

    def table(name, rows):
        data = list(rows)
        buf = io.StringIO(newline='')
        writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in data for k in r)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
        payload = buf.getvalue().encode()
        if args.output:
            (args.output / name).write_bytes(payload)
        else:
            check((HERE / name).read_bytes() == payload, f'CSV mismatch {name}')
        print(name, len(data))
    table('exact.csv', exact())
    table('diagnostics.csv', diagnostics())
    table('providers.csv', providers())
    table('frames.csv', end_to_end())
    script = digest(TOOLS / 'benchmark_cpu_boundary.py')
    for name in ('paired', 'quiet', 'verified'):
        binaries = dict(EXT, candidate=FINAL) if name == 'verified' else EXT
        doc = json.loads(gzip.decompress((HERE / f'{name}.json.gz').read_bytes()))
        check(all(r['extension'] == binaries[role] for pair in doc['pairs']
                  for role, batch in pair.items() for r in batch), 'wrong paired binary')
        table(name + '.json.csv', paired.summarize(doc, script))
    rows, counts = boundary.records(HERE / 'raw', script)
    check(all(r['extension'] == EXT[r['role']] for r in rows), 'wrong boundary binary')
    table('boundary.csv', rows)
    print(counts)
    final = {}
    for path in sorted((HERE / 'final').glob('*.jsonl.gz')):
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                r = json.loads(line, object_pairs_hook=boundary.unique)
                key = boundary.check(r, 'candidate', script)
                check(key not in final and r['extension'] == FINAL, 'wrong final trial')
                final[key] = boundary.summarize(key, r)
    wanted = {(r['role'], r['case'], r['bits'], r['mode'], r['calls'], bool(r['fresh']))
              for r in rows if r['role'] == 'candidate'
              and (r['case'] in ('small', 'square') or r['calls'] < 1000)}
    check(set(final) == wanted, 'incomplete final sweep')
    table('final.csv', (final[k] for k in sorted(final)))
    print('Final wheel calls', sum(r['calls'] for r in final.values()))


if __name__ == '__main__':
    main()
