#!/usr/bin/env python3
"""Two authenticated stdio endpoints. No automatic connection or retransmission."""
import argparse
import asyncio
import json
import random
import shlex
import sys
import time
from contextlib import AsyncExitStack

from fabric_profiler import NOW, percentile, require

LIMIT = 18
SHAPES = ((65536, 16, 1), (2048, 1024, 64))
SIZES = (4096, 65536, 262144, 4194304)
NODES = ("xeon", "spark")


def checksum(data):
    value = 14695981039346656037
    for b in data:
        value = ((value ^ b) * 1099511628211) & 0xffffffffffffffff
    return value


class Endpoint:
    def __init__(self, cmd):
        self.cmd = shlex.split(cmd)
        self.bound = {}
        self.sequence = 0
        self.lease = 1

    async def __aenter__(self):
        start = NOW()
        self.proc = await asyncio.create_subprocess_exec(*self.cmd,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            gpu, mapped, engine = map(int, await self.line("axon-fabric-1", 3))
            require(gpu in (0, 1) and mapped in (0, 1) and engine > 0, "invalid worker")
            self.meta = dict(gpu=gpu, mapped=mapped, engine_ns=engine, startup_ns=NOW()-start)
            return self
        except BaseException:
            await self.__aexit__(True, None, None)
            raise

    async def __aexit__(self, error, *_):
        try:
            if not error:
                await self.write("quit")
                self.meta["rss_kib"] = int((await self.line("closed", 1))[0])
                require(await asyncio.wait_for(self.proc.wait(), LIMIT) == 0, "worker error")
        finally:
            if self.proc.returncode is None:
                self.proc.stdin.close()
                try:
                    await asyncio.wait_for(self.proc.wait(), 3)
                except asyncio.TimeoutError:
                    self.proc.kill()
                    await self.proc.wait()

    async def write(self, text, body=b""):
        self.proc.stdin.write(text.encode("ascii") + b"\n")
        if body:
            self.proc.stdin.write(body)
        await asyncio.wait_for(self.proc.stdin.drain(), LIMIT)

    async def line(self, prefix, count, optional=False):
        line = await asyncio.wait_for(self.proc.stdout.readline(), LIMIT)
        if optional and line == b"unavailable\n":
            return None
        parts = line.decode("ascii").split()
        require(line.endswith(b"\n") and len(parts)==count+1 and parts[0]==prefix,
                "missing or invalid " + prefix)
        return parts[1:]

    async def body(self, n):
        require(0 < n <= 4194304, "response extent")
        return await asyncio.wait_for(self.proc.stdout.readexactly(n), LIMIT)

    async def load(self, obj, offset, m, k, n, w, crc):
        start = NOW()
        await self.write(f"load {obj} {offset} {m} {k} {n} {crc}", w)
        a, g, v, c, cost = map(int, await self.line("loaded", 5))
        require((a, v, c) == (obj, 1, crc) and g>0, "load key")
        self.key = f"{a} {g} {v} {c} {offset}"
        self.output = m*n*4
        return dict(wall_ns=NOW()-start, publish_ns=cost, weight_bytes=len(w), version=v, checksum=c)

    async def plan(self, name):
        await self.write("plan " + name)
        r = await self.line("plan", 6, True)
        if not r:
            return None
        require(r[0] == name, "plan mismatch")
        return dict(name=name, setup_ns=int(r[1]), kernel=r[2], upload=int(r[3]),
                    physical=int(r[4]), device=int(r[5]))

    async def sample(self, count, x, ref):
        await self.write(f"sample {count}", x)
        *values, crc = map(int, await self.line("sample", count+1))
        data = await self.body(self.output)
        require(min(values)>0 and data==ref, "local numeric mismatch")
        return values

    async def save(self, slot):
        await self.write(f"save {slot}")
        require(await self.line("saved",1)==[str(slot)], "binding failed")
        self.bound[slot] = self.key, self.output

    async def result(self, i, output):
        a, b, n, crc, cost, h2d, d2h, local, gdr, mapped = map(int, await self.line("result",10))
        require((a,b,n)==(i,self.lease,output), "wrong result identity")
        return await self.body(n), dict(compute_ns=cost, response_bytes=n, h2d=h2d,
            d2h=d2h, local=local, gdr=gdr, mapped=mapped, checksum=crc)

    async def execute(self, slot, x, crc, check_replay=False):
        key, expected = self.bound[slot]
        self.sequence += 1
        i = self.sequence
        start = NOW()
        # A lost response is never permission to submit the computation again.
        await self.write(f"run {slot} {i} {self.lease} {key} {crc}", x)
        data, r = await self.result(i, expected)
        require(r["compute_ns"]>0, "unexpected replay")
        if check_replay:
            await self.write(f"lookup {i} {self.lease}")
            replay, cached = await self.result(i, expected)
            require(replay==data and cached["compute_ns"]==0, "invalid journal replay")
        reply = NOW()
        await self.write(f"ack {i} {self.lease}")
        require(await self.line("ack",1)==[str(i)], "missing ACK")
        r.update(id=i, request_bytes=len(x), reply_ns=reply-start, ack_ns=NOW()-reply)
        return data, r


async def stage(endpoints, rng, session):
    trials = []
    for n in SIZES:
        modes = [0,1]
        rng.shuffle(modes)
        seed = rng.randrange(10000)
        pattern = bytes((seed + 17*i + i//127) & 255 for i in range(n))
        for device in modes:
            async def setup(ep):
                await ep.write(f"slots {n} {seed} {device}")
                return int((await ep.line("ready",1))[0])
            pre = await asyncio.gather(*(setup(ep) for ep in endpoints))
            for i in range(12 if n==4194304 else 40):
                directions = [0,1]
                rng.shuffle(directions)
                for index in directions:
                    a,b = endpoints[index],endpoints[1-index]
                    seq=len(trials)+1
                    start=NOW()
                    await a.write(f"pull {seq}")
                    reply, crc, read, d2h=map(int, await a.line("data",4))
                    require(reply==seq, "stale pull")
                    body=await a.body(n)
                    mid=NOW()
                    await b.write(f"push {seq} {crc}", body)
                    rid, confirm, version, store, h2d, check_d2h=map(int, await b.line("stored",6))
                    elapsed=NOW()-start
                    require((rid, confirm, version)==(seq,crc,i+2) and pattern==body and
                            d2h==h2d==check_d2h==device*n, "staged integrity failure")
                    trials.append(dict(seq=seq,source=NODES[index], device=device, size=n, setup_ns=pre,
                                      wall_ns=elapsed, first_leg_ns=mid-start, read_ns=read, store_ns=store,
                                      version=version, d2h=d2h, h2d=h2d, validation_d2h=check_d2h,
                                      checksum=confirm, order=directions.index(index)))
    return dict(schema="axon.fabric.stage.1",session=session,trials=trials)


def score(r):
    return (0.8*percentile(r["train"],50)+0.2*percentile(r["train"],99)+r["setup_ns"]/1000)


async def product(endpoints,rng,session,shape):
    import numpy as np
    m,k,n=SHAPES[shape]
    seed=1700+session*31+shape
    data=np.random.default_rng(seed)
    w=data.integers(-3,4,(m,k),dtype=np.int16).astype("<f4")
    inputs=[data.integers(-2,3,(k,n),dtype=np.int16).astype("<f4") for _ in range(4)]
    expected=[(w.astype("f8") @ x.astype("f8")).astype("<f4").tobytes() for x in inputs]
    xs=[x.tobytes() for x in inputs]
    xcrc=[checksum(x) for x in xs]
    profiles=[]
    for part in (0,1):
        rows=m//2 if part else m
        size=rows*n*4
        for endpoint,ep in enumerate(endpoints):
            offset=part*endpoint*rows
            body=w[offset:offset+rows].tobytes()
            load=await ep.load(1+part,offset,rows,k,n,body,checksum(body))
            for use_gpu in (0,1):
                arms=(["cpu1","cpu2","cpu4"]+([] if endpoint else ["blas1","blas2","blas4"])
                      if not use_gpu else ["dma"] + (["mapped"] if ep.meta["mapped"] else [])
                      + (["lt"] if n>1 else ["gdr"]))
                rng.shuffle(arms)
                measured=[]
                unsupported=[]
                for name in arms:
                    result=await ep.plan(name)
                    if not result:
                        unsupported.append(name)
                        continue
                    result["train"]=await ep.sample(24,xs[0],expected[0][offset*n*4:offset*n*4+size])
                    measured.append(result)
                best=min(measured,key=score)
                prepare=await ep.plan(best["name"])
                require(prepare is not None, "selected arm unavailable")
                test=await ep.sample(48,xs[1],expected[1][offset*n*4:offset*n*4+size])
                slot=part*2+use_gpu
                await ep.save(slot)
                profiles.append(dict(node=NODES[endpoint], gpu=use_gpu, slot=slot, rows=rows,
                                 first=offset,load=load,calibration=measured,unavailable=unsupported,
                                 chosen=best["name"],setup=prepare,local_hold=test))
    # One untimed replay check per endpoint before starting the matched holdout.
    for ep in endpoints:
        out,_=await ep.execute(1,xs[0],xcrc[0],True)
        require(out==expected[0],"warmup failed")
    samples=[]
    for i in range(24):
        arms=[("xeon",0),("spark",0),("both",0),("xeon",1),("spark",1),("both",1)]
        rng.shuffle(arms)
        q=2+i%2
        for pos,(target,gpu) in enumerate(arms):
            slot=gpu+2*(target=="both")
            selected=endpoints if target=="both" else [endpoints[NODES.index(target)]]
            start=NOW()
            result=await asyncio.gather(*(ep.execute(slot,xs[q],xcrc[q]) for ep in selected))
            receive=NOW()
            out=b"".join(r[0] for r in result)
            end=NOW()
            require(out==expected[q], "assembled output mismatch")
            samples.append(dict(sample=i,order=pos,target=target,gpu=gpu,slot=slot,
                               wall_ns=end-start,merge_ns=end-receive,parts=[r[1] for r in result]))
    return dict(schema="axon.fabric.product.1", session=session,shape=[m,k,n],seed=seed,
                profiles=profiles,samples=samples,verified=True)


async def main(args):
    async with AsyncExitStack() as stack:
        endpoints=[await stack.enter_async_context(Endpoint(cmd)) for cmd in (args.xeon,args.spark)]
        require(all(ep.meta["gpu"] for ep in endpoints),"two explicit CUDA endpoints required")
        rng=random.Random(873+args.session)
        if args.case=="stage":
            result=await stage(endpoints,rng,args.session)
        else:
            result=await product(endpoints,rng,args.session,int(args.case))
    result.update(endpoints=[e.meta for e in endpoints],transport="trusted_stdio_two_legs")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--trusted",action="store_true",required=True)
    parser.add_argument("--xeon",required=True,help="authenticated worker command")
    parser.add_argument("--spark",required=True,help="authenticated worker command")
    parser.add_argument("--session",type=int,choices=(1,2,3),required=True)
    parser.add_argument("--case",choices=("stage","0","1"),required=True)
    print(json.dumps(asyncio.run(main(parser.parse_args())),separators=(",",":"),allow_nan=False))
