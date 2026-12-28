#!/usr/bin/env python3
"""An authenticated stdio probe. Never opens a listener or persists a host name."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import platform
import random
import shlex
import struct
import subprocess
import sys
import time
import zlib

NOW = time.perf_counter_ns
SIZES = (0, 4, 4096, 65536, 262144, 1048576, 4194304)
COMMAND = struct.Struct("!III")
REPLY = struct.Struct("!IIQ")
PAYLOAD = random.Random(764).randbytes(max(SIZES))
CRC = {n: zlib.crc32(PAYLOAD[:n]) for n in SIZES}
LIMIT = 30


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def command(*args):
    try:
        return subprocess.check_output(args, text=True, timeout=5, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return ""


def route(peer, status):
    if not peer:
        return "not_observed"
    for p in (status.get("Peer") or {}).values():
        if peer not in (p.get("TailscaleIPs") or []):
            continue
        if not p.get("Online") or not p.get("Active"):
            return "unknown"
        if p.get("PeerRelay"):
            return "peer_relay"
        if p.get("CurAddr"):
            return "direct"
        if p.get("Relay"):
            return "derp"
    return "unknown"


def path_type(peer):
    return route(peer, json.loads(command("tailscale", "status", "--json") or "{}"))


def inventory():
    memory = {line.split(":")[0]: int(line.split()[1]) * 1024
              for line in read("/proc/meminfo").splitlines()
              if line.startswith(("MemTotal:", "MemAvailable:"))}
    nics = []
    for link in sorted(Path("/sys/class/net").glob("*/device")):
        nic = link.parent
        if read(nic / "operstate") != "up":
            continue
        nics.append(dict(driver=(link / "driver").resolve().name,
                         speed_mbps=number(read(nic / "speed")),
                         numa=number(read(link / "numa_node")),
                         tx_queues=len(list((nic / "queues").glob("tx-*"))),
                         rx_queues=len(list((nic / "queues").glob("rx-*"))),
                         tx_queue_limit=number(read(nic / "tx_queue_len"))))
    ports = [dict(state=read(p / "state"), rate=read(p / "rate"), link=read(p / "link_layer"))
             for p in Path("/sys/class/infiniband").glob("*/ports/*")]
    keys = "index,name,compute_cap,driver_version,memory.used,memory.total,utilization.gpu,display_active,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max"
    gpus = []
    for line in command("nvidia-smi", "--query-gpu=" + keys,
                        "--format=csv,noheader,nounits").splitlines():
        fields = line.split(", ")
        if len(fields) != 13:
            continue
        pci = Path("/sys/bus/pci/devices") / fields[8].lower()[-12:]
        gpus.append(dict(index=int(fields[0]), model=fields[1], cc=fields[2], driver=fields[3],
                         used_mib=number(fields[4]), total_mib=number(fields[5]), busy_pct=number(fields[6]),
                         display=fields[7], numa=number(read(pci / "numa_node")),
                         gen=number(fields[9]), width=number(fields[10]),
                         max_gen=number(fields[11]), max_width=number(fields[12])))
    ctrl = os.getenv("SSH_CONNECTION", "").split()
    return dict(arch=platform.machine(), kernel=platform.release(), cpu_count=os.cpu_count(),
                numa_nodes=len(list(Path("/sys/devices/system/node").glob("node[0-9]*"))),
                memory=memory, nics=nics, gpu=gpus, rdma_ports=ports,
                nvidia_peermem=Path("/sys/module/nvidia_peermem").is_dir(),
                verbs_nodes=len(list(Path("/dev/infiniband").glob("uverbs*"))),
                path=path_type(ctrl[0] if ctrl else None))


def serve():
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    dst.write(json.dumps(inventory()).encode() + b"\n")
    dst.flush()
    while True:
        command_bytes = src.read(COMMAND.size)
        if not command_bytes:
            return
        seq, up, down = COMMAND.unpack(command_bytes)
        require(up in SIZES and down in SIZES and not (up and down), "probe size")
        if seq == 0:
            require(up == down == 0, "bad end marker")
            dst.write(json.dumps(inventory()).encode() + b"\n")
            dst.flush()
            return
        start = NOW()
        data = src.read(up)
        require(len(data) == up and zlib.crc32(data) == CRC[up], "request mismatch")
        if down:
            dst.write(memoryview(PAYLOAD)[:down])
        dst.write(REPLY.pack(seq, CRC[up or down], NOW() - start))
        dst.flush()


def percentile(samples, p):
    return sorted(samples)[math.ceil(len(samples) * p / 100) - 1]


def summarize(samples):
    groups = {}
    for r in samples:
        groups.setdefault((r["direction"], r["size"], r["window"]), []).append(r)
    result = []
    for (direction, size, window), group in sorted(groups.items()):
        times = [x["wall_ns"] for x in group]
        queues = [x["queue_ns"] for x in group]
        p50, p99 = (percentile(times, p) for p in (50, 99))
        result.append(dict(direction=direction, size=size, window=window, n=len(group),
                           p50_ns=p50, p99_ns=p99, max_ns=max(times),
                           queue_p50_ns=percentile(queues, 50), queue_p99_ns=percentile(queues, 99),
                           payload_Bps=int(size * 1e9 / p50), tail_Bps=int(size * 1e9 / p99)))
    return result


def valid(profile, now, path, revision):
    # A recorded path is not authority to reconnect or a device identity.
    # Match a caller-owned revision and fail closed on corrupt snapshots.
    try:
        return _valid(profile, now, path, revision)
    except (KeyError, AttributeError, TypeError, IndexError, ValueError, ArithmeticError):
        return False


def _valid(profile, now, path, revision):
    if profile.get("schema") != "axon.fabric.link.1" or path not in ("direct", "derp", "peer_relay"):
        return False
    def topology(end):
        return (end["nics"], end["rdma_ports"], end.get("arch"), end.get("numa_nodes"),
                end.get("verbs_nodes"), end.get("nvidia_peermem"),
                [[g[k] for k in ("index","model","cc","driver","numa","max_gen","max_width")]
                 for g in end.get("gpu", [])])
    return (type(revision) is int and revision > 0 and profile["revision"] == revision and
            profile["time_ns"] <= now < profile["expires_ns"] <= profile["time_ns"] + 3600 * 10**9 and
            profile["before"]["path"] == path == profile["after"]["path"] and
            topology(profile["before"]) == topology(profile["after"]) and
            all(s["size"] in SIZES and s["wall_ns"] > 0 and s["queue_ns"] >= 0 and
                s["window"] in (1, 4) and s["direction"] in ("ping", "upload", "download")
                for s in profile["samples"]) and
            len(profile["samples"]) > 0 and profile["summary"] == summarize(profile["samples"]))


async def probe(args):
    started = NOW()
    proc = await asyncio.create_subprocess_exec(*shlex.split(args.worker), "--serve",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=1 << 17)
    try:
        async def line():
            return json.loads(await asyncio.wait_for(proc.stdout.readline(), LIMIT))
        before = await line()
        setup = NOW() - started
        seq, samples = 0, []
        async def burst(direction, size, window, warm=False):
            nonlocal seq
            up, down = (size, 0) if direction == "upload" else (0, size)
            queued = NOW()
            for position in range(window):
                seq += 1
                start = NOW()
                proc.stdin.write(COMMAND.pack(seq, up, down))
                if up:
                    proc.stdin.write(memoryview(PAYLOAD)[:up])
                await asyncio.wait_for(proc.stdin.drain(), LIMIT)
                sent = NOW()
                data = await asyncio.wait_for(proc.stdout.readexactly(down + REPLY.size), LIMIT)
                ack, checksum, service = REPLY.unpack_from(data, down)
                require(ack == seq and checksum == CRC[size] and
                        zlib.crc32(memoryview(data)[:down]) == CRC[down], "response mismatch")
                end = NOW()
                if not warm:
                    samples.append(dict(seq=seq, direction=direction, size=size, window=window,
                                        position=position, wall_ns=end-start, queue_ns=start-queued,
                                        submit_ns=sent-start, remote_service_ns=service))
        for _ in range(3):
            await burst("ping", 0, 1, True)
        cases = [("ping", 0, 1)] * 48
        for d in ("upload", "download"):
            for n in SIZES[1:]:
                cases.extend([(d, n, 1)] * (48 if n <= 65536 else 12 if n <= 262144 else 4))
            cases.extend([(d, 65536, 4)] * 6)
        random.Random(args.session * 79).shuffle(cases)
        for trial in cases:
            await burst(*trial)
        proc.stdin.write(COMMAND.pack(0, 0, 0))
        after = await line()
        require(await asyncio.wait_for(proc.wait(), LIMIT) == 0, "worker exit")
        measured = time.time_ns()
        return dict(schema="axon.fabric.link.1", session=args.session, revision=args.revision,
                    time_ns=measured, expires_ns=measured + args.ttl * 10**9, before=before,
                    after=after, setup_ns=setup, samples=samples, summary=summarize(samples))
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--serve", action="store_true")
    p.add_argument("--trusted", action="store_true")
    p.add_argument("--worker")
    p.add_argument("--ttl", type=int, default=600)
    p.add_argument("--session", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--revision", type=int, default=1)
    args = p.parse_args()
    if args.serve:
        serve()
    else:
        if not (args.trusted and args.worker and 1 <= args.ttl <= 3600 and args.revision > 0):
            p.error("supply a trusted authenticated worker and valid profile limits")
        print(json.dumps(asyncio.run(probe(args)), allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
