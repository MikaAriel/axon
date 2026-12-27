"""Runs the AXON frame allocation and locality tests on the pinned bare-metal CPU."""
import csv, io, os, subprocess,sys,random
from pathlib import Path
if subprocess.run(['systemd-detect-virt'],text=True,capture_output=True).stdout.strip()!='none':
    sys.exit('Expected bare metal')
cpu=int(sys.argv[1])
os.sched_setaffinity(0,{cpu})
output=Path(sys.argv[2])
rows=[]
for size in [1024,8192]:
    rng=random.Random(1729)
    signatures=set()
    order=['heap','pool','local']
    for r in range(8):
        if r%2==0: rng.shuffle(order)
        else: order.reverse()
        for mode in order:
            p=subprocess.run(['build/axon_counters','--workload',mode,'--bytes',str(size),
                              '--simultaneous','8','--iterations','65536'],capture_output=True,text=True,check=True)
            data=list(csv.DictReader(io.StringIO(p.stdout)))
            assert len(data)==6
            for row in data:
                assert row['workload']==mode and int(row['frame_bytes'])==size
                if row['event'] in ('cycles','instructions') and row['status'] not in ('counted','multiplexed'):
                    raise RuntimeError(row)
                signatures.add(row['checksum'])
                rows.append(dict(cpu=cpu,round=r,**row))
    assert len(signatures)==1
with output.open('x') as out:
    writer=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
print('verified',len(rows),'observations')
