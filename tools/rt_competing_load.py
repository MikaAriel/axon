#!/usr/bin/env python3
"""Run one diagnostic under measured memory traffic or local TCP traffic."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic_ns


def run(cpu, mode, output, command):
    original = os.sched_getaffinity(0)
    if cpu not in original or not command:
        raise ValueError("need an allowed load CPU and a command")
    with output.open("x") as stream, ExitStack() as stack:
        try:
            os.sched_setaffinity(0, {cpu})
            if mode == "memory":
                size = 32 << 20
                src, dst = bytes([117])*size, bytearray(size)

                def cycle():
                    memoryview(dst)[:] = src
            else:
                size = 4096
                src, dst = bytes([117])*size, bytearray(size)
                server = stack.enter_context(socket.socket())
                server.bind(("127.0.0.1", 0))
                server.listen(1)
                tx = stack.enter_context(socket.create_connection(server.getsockname(), timeout=2))
                rx = stack.enter_context(server.accept()[0])
                rx.settimeout(2)

                def cycle():
                    tx.sendall(src)
                    view = memoryview(dst)
                    while view:
                        got = rx.recv_into(view)
                        if not got:
                            raise RuntimeError("local TCP peer closed")
                        view = view[got:]
            cycle()
            if src != dst:
                raise RuntimeError("incorrect payload")
            start = monotonic_ns()
            # Give the child its original CPU mask for its own placement checks.
            os.sched_setaffinity(0, original)
            with subprocess.Popen(command) as job:
                count = 0
                try:
                    os.sched_setaffinity(0, {cpu})
                    while job.poll() is None:
                        cycle()
                        count += 1
                finally:
                    if job.poll() is None:
                        job.terminate()
                end = monotonic_ns()
                job.wait()
            if not count or dst != src:
                raise RuntimeError("no valid competing load")
            print(json.dumps(dict(load=mode, cpu=cpu, start_ns=start, end_ns=end, cycles=count,
                                  payload_bytes=size, total_bytes=count*size, exit_code=job.returncode)), file=stream)
            return job.returncode
        finally:
            os.sched_setaffinity(0, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--load", required=True, choices=("memory", "network"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    sys.exit(run(args.cpu, args.load, args.output, cmd))
