"""Exercise the actual worker entry point without a GPU or network listener."""
import asyncio
import pathlib
import shlex
import struct
import sys
import unittest

sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"tools"))
import benchmark_fabric as bench
import check_fabric_delta as delta
import fabric_profiler as link

BINARY=sys.argv.pop() if len(sys.argv)>1 else "axon_fabric_worker"


def f32(*numbers):
    return struct.pack("<"+"f"*len(numbers),*numbers)


class Tests(unittest.IsolatedAsyncioTestCase):
    def test_route(self):
        peer={"TailscaleIPs":["mock"],"Active":True,"Online":True,"Relay":"r"}
        data={"Peer":{"a":peer}}
        self.assertEqual(link.route("mock",data),"derp")
        peer.update(CurAddr="p")
        self.assertEqual(link.route("mock",data),"direct")
        peer.update(PeerRelay="peer")
        self.assertEqual(link.route("mock",data),"peer_relay")
        peer.update(Active=False)
        self.assertEqual(link.route("mock",data),"unknown")
        report=dict(time_ns=7,expires_ns=9,revision=1,schema="axon.fabric.link.1",
            before=dict(path="direct",nics=[],rdma_ports=[]),after=dict(path="direct",nics=[],rdma_ports=[]),
            samples=[dict(direction="upload",size=4,window=1,wall_ns=10,queue_ns=2)])
        report["summary"]=link.summarize(report["samples"])
        self.assertTrue(link.valid(report,8,"direct",1))
        self.assertFalse(link.valid(report,9,"direct",1))
        self.assertFalse(link.valid(report,8,"derp",1))
        self.assertFalse(link.valid(report,8,"direct",2))
        for broken in (None, {}, dict(report, summary=[]), dict(report, samples=[{}])):
            self.assertFalse(link.valid(broken,8,"direct",1))
        report["after"]["verbs_nodes"]=1
        self.assertFalse(link.valid(report,8,"direct",1))

    async def test_delta(self):
        reports = await delta.run(shlex.join([BINARY,"--cpu"]))
        self.assertEqual(len(reports[0]["records"]),3)

    async def test_worker(self):
        async with bench.Endpoint(shlex.join([BINARY,"--cpu"])) as a:
            w=f32(1,2,-1,4,2,0,1,1)
            await a.load(3,0,4,2,1,w,bench.checksum(w))
            await a.plan("cpu2")
            x=f32(2,-1)
            y=f32(0,-6,4,1)
            await a.sample(2,x,y)
            await a.save(0)
            out,r=await a.execute(0,x,bench.checksum(x),True)
            self.assertEqual(out,y)
            self.assertEqual(r["checksum"],bench.checksum(y))
            await a.write("slots 4096 47 0")
            await a.line("ready",1)
            await a.write("pull 1")
            _,crc,_,_=await a.line("data",4)
            data=await a.body(4096)
            self.assertEqual(int(crc),bench.checksum(data))
            await a.write("push 1 "+crc,data)
            self.assertEqual((await a.line("stored",6))[2],"2")

    async def test_fail_closed(self):
        for bad in ["load 1 0 65537 2 1 1","slots 4194308 1 0","slots 32 1 1",
                    "run 3 7 1 2 1 1 0 0 0","lookup 1 1","ack 1 1","save 4","A"*1000,"quit xyz","quit\0"]:
            with self.assertRaises(ValueError):
                async with bench.Endpoint(shlex.join([BINARY,"--cpu"])) as a:
                    await a.write(bad)
                    await a.line("accepted",0)


if __name__=="__main__":
    unittest.main()
