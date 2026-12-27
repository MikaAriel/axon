"""Run the same 1 kHz benchmark with bounded competing work on its submission CPU."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import subprocess
import time


def compete(cpu, mode, ready, stop):
    os.sched_setaffinity(0, {cpu})
    buf = bytearray(16 * 1024)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        if mode == "udp":
            sock.bind(("127.0.0.1", 0))
            sock.connect(sock.getsockname())
            sock.settimeout(1)
        ready.set()
        limit = time.monotonic() + 20
        while not stop.is_set() and time.monotonic() < limit:
            end = time.monotonic_ns() + 500_000
            while time.monotonic_ns() < end:
                if mode == "udp":
                    sock.send(buf[:512])
                    if len(sock.recv(512)) != 512:
                        raise RuntimeError("loopback datagram error")
                else:
                    buf.reverse()
            time.sleep(0.0015)
        if not stop.is_set():
            raise RuntimeError("load expired before benchmark")


def run(args, loads):
    workers = []
    stop = mp.Event()
    try:
        for mode in loads:
            ready = mp.Event()
            worker = mp.Process(target=compete, args=(args.cpu, mode, ready, stop))
            worker.start()
            workers.append(worker)
            if not ready.wait(3):
                raise RuntimeError("background worker failed")
        command = [str(args.exe.resolve()), "--samples", "--cpu", str(args.cpu),
                   "--gemm", "32", "--precision", "32", "--period-us", "1000", "--iterations", "5000"]
        if args.rt:
            command.append("--require-rt")
        record = json.loads(subprocess.check_output(command, timeout=16))
    finally:
        stop.set()
        for worker in workers:
            worker.join()
    if any(worker.exitcode for worker in workers):
        raise RuntimeError("load failed")
    record["competing_loads"] = loads
    name = "load-" + ("-".join(loads) or "idle")
    with (args.output / (name + ".json")).open("x") as stream:
        json.dump(record, stream, separators=(",", ":"))
    print(name, record["deadline_misses"], record["max_consecutive_misses"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--rt", action="store_true")
    args = parser.parse_args()
    for loads in ([], ["memory"], ["udp"], ["memory", "udp"]):
        run(args, loads)
