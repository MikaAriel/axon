#!/usr/bin/env python3
"""Opt-in two-worker AXON CPU demo. Commands, stderr and peer text stay private."""
import argparse
import asyncio
import json
import math
import random
import shlex
import statistics
import struct
import sys
import time

ROWS, COLS = 128, 256
SIZE = ROWS * COLS
TIMEOUT = 10
KERNELS = ("baseline", "gemv_avx2_fma", "gemv_avx2", "gemv_neon")
FAILURES = (OSError, EOFError, ValueError, asyncio.TimeoutError)


def check(condition):
    if not condition:
        raise ValueError("invalid worker reply")


class Worker:
    def __init__(self, command):
        self.argv = shlex.split(command)
        check(self.argv)
        self.proc = None
        self.calls = 0

    async def exchange(self, command, payload=b"", output=0):
        async def transfer():
            if command:
                self.proc.stdin.write(command.encode("ascii") + b"\n" + payload)
                await self.proc.stdin.drain()
            header = await self.proc.stdout.readline()
            check(header.endswith(b"\n"))
            data = await self.proc.stdout.readexactly(output)
            return header.decode("ascii").split(), data

        start = time.perf_counter_ns()
        tokens, data = await asyncio.wait_for(transfer(), TIMEOUT)
        return tokens, data, time.perf_counter_ns() - start

    async def start(self):
        started = time.perf_counter_ns()
        self.proc = await asyncio.create_subprocess_exec(
            *self.argv, "--worker", stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=1024)
        hello, _, _ = await self.exchange("")
        check(len(hello) == 2 and hello[0] == "axon-shard-1" and hello[1] in KERNELS)
        startup = time.perf_counter_ns() - started
        rtt, probe, compute = [], [], []
        payload = random.Random(47).randbytes(SIZE)
        for _ in range(5):
            tokens, _, ns = await self.exchange("ping")
            check(tokens == ["pong"])
            rtt.append(ns)
        for _ in range(3):
            tokens, _, ns = await self.exchange("probe", payload)
            check(tokens == ["ok"])
            probe.append(ns)
            tokens, _, _ = await self.exchange("sample")
            check(len(tokens) == 1 and int(tokens[0]) > 0)
            compute.append(int(tokens[0]))
        # Effective upload rate includes acknowledgment. No clock sync needed.
        return dict(kernel=hello[1], startup_ns=startup, rtt_ns=rtt, probe_ns=probe,
                    probe_bytes=SIZE, sample_gemv_ns=compute,
                    bytes_per_second=SIZE * 1e9 / statistics.median(probe),
                    verified=dict(cpu=True, nccl=False, nixl=False, gpudirect=False))

    async def stage(self, index, data):
        tokens, _, ns = await self.exchange(f"put {index} 1", data)
        check(tokens == ["stored", str(index), "1"])
        return ns

    async def run(self, index, sequence):
        tokens, data, ns = await self.exchange(f"run {index} 1 {sequence}", output=4 * ROWS)
        i, version, seq, inner_ns, dispatches = map(int, tokens)
        self.calls += 1
        check((i, version, seq, dispatches) == (index, 1, sequence, self.calls) and inner_ns > 0)
        return struct.unpack(f"<{ROWS}f", data), dict(shard=index, wall_ns=ns,
                local_peer_ns=inner_ns, local_peer_dispatches=dispatches)

    async def close(self):
        if self.proc is None or self.proc.returncode is not None:
            return
        self.proc.stdin.close()
        try:
            await asyncio.wait_for(self.proc.wait(), 2)
        except asyncio.TimeoutError:
            if self.proc.returncode is None:
                self.proc.kill()
            await self.proc.wait()


async def place(local, profiles, i):
    fields = []
    for p in profiles:
        fields.extend((statistics.median(p["sample_gemv_ns"]) / ROWS,
                       statistics.median(p["rtt_ns"]), p["bytes_per_second"])
                      if p else (0, 0, 0))
    command = f"plan {i} 1 {int(bool(profiles[1]))} " + " ".join(map(str, fields))
    tokens, _, _ = await local.exchange(command)
    owner, hit, size, cost, advised, estimate = tokens
    owner, hit, size, advised = map(int, (owner, hit, size, advised))
    check(owner == (i if profiles[1] else 0) and hit == int(i == owner))
    check(size == 4 * ROWS + (0 if hit else SIZE) and advised in (0, 1))
    check(all(math.isfinite(float(x)) and float(x) > 0 for x in (cost, estimate)))
    return dict(first_row=i * ROWS, rows=ROWS, worker=owner, resident=bool(hit),
                payload_bytes=size, estimated_ns=float(cost),
                may_stage_worker=advised, may_stage_estimated_ns=float(estimate))


async def benchmark(args, record):
    local, peer = Worker(args.local), Worker(args.peer)
    workers = [local, peer]
    matrix = random.Random(42).randbytes(2 * SIZE)
    reference = tuple(sum(value * (col % 13 + 1) for col, value in enumerate(matrix[j:j + COLS]))
                      for j in range(0, len(matrix), COLS))
    start = time.perf_counter_ns()
    try:
        profiles = [await local.start(), None]
        stage_ns = [await local.stage(0, matrix[:SIZE])]
        try:
            remote = await peer.start()
            stage_ns.append(await peer.stage(1, matrix[SIZE:]))
            profiles[1] = remote
        except FAILURES:
            # Only preflight and immutable input staging have happened.
            record["fallback"] = "peer_unavailable_before_run"
        plan = [await place(local, profiles, i) for i in range(2)]
        if not plan[1]["resident"]:
            stage_ns.append(await local.stage(1, matrix[SIZE:]))
        record.update(profiles=profiles, stage_ns=stage_ns, plan=plan,
                      setup_ns=time.perf_counter_ns() - start, samples=[])
        for seq in range(1, args.repeats + 1):
            # Once any RUN may have been written, a failure ends the experiment.
            record["status"] = "run_unconfirmed_no_retry"
            before = time.perf_counter_ns()
            if plan[1]["worker"] == 1:
                replies = await asyncio.gather(local.run(0, seq), peer.run(1, seq))
            else:
                replies = [await local.run(i, seq) for i in range(2)]
            output = replies[0][0] + replies[1][0]
            elapsed = time.perf_counter_ns() - before
            record["status"] = "wrong_output_no_retry"
            check(output == reference)
            record["samples"].append(dict(sequence=seq, wall_ns=elapsed,
                                           shards=[reply[1] for reply in replies]))
        record.update(status="verified", verified_rows_per_repeat=len(reference),
                      output_sum=sum(reference), setup_and_runs_ns=time.perf_counter_ns() - start)
    finally:
        await asyncio.gather(*(worker.close() for worker in workers), return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted", action="store_true", required=True,
                        help="I trust both commands and their authenticated transport")
    parser.add_argument("--local", required=True, help="worker executable command without --worker")
    parser.add_argument("--peer", required=True, help="second command, optionally via authenticated SSH")
    parser.add_argument("--require-peer", action="store_true", help="exit nonzero on local fallback")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("repeats must be in 1..100")
    record = dict(schema="axon-shard-1", transport="caller_stdio", endpoint="LocalPeer",
                  operation="axon_math_gemv_f32", shape=[2 * ROWS, COLS], version=1,
                  placement="resident_only", repeats=args.repeats,
                  status="setup_failed", fallback=None)
    try:
        asyncio.run(benchmark(args, record))
    except FAILURES:
        pass
    print(json.dumps(record, allow_nan=False, indent=2))
    return int(record["status"] != "verified" or bool(args.require_peer and record["fallback"]))


if __name__ == "__main__":
    sys.exit(main())
