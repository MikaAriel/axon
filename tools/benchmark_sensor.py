#!/usr/bin/env python3
"""Measure a thermal sensor and a reusable AXON RFFT over a stdio request stream."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import select
import subprocess
import sys
from time import perf_counter_ns as now

SCHEMA = "axon.sensor.v1"
THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")
MAX_SAMPLES = 4096


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(doc):
    data = {k: v for k, v in doc.items() if k != "digest"}
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def temperature(value):
    require(type(value) is int and -273150 <= value <= 300000, "invalid millidegrees")
    return value


def serve(size, fixture):
    import numpy as np
    import axon

    pool = axon.BufferPool(block_bytes=(size + 2) * 8, slots=3)
    window = pool.empty(size, dtype="float64")
    spectrum = pool.empty(size // 2 + 1, dtype="complex128")
    amplitude = pool.empty(size // 2 + 1, dtype="float64")
    window.fill(0)
    fft = axon.prepare_fft(window, spectrum, op="rfft")
    ac = amplitude[1:]
    mock = fixture.open() if fixture else None
    print(json.dumps(dict(schema=SCHEMA, size=size, source="fixture" if mock else str(THERMAL),
                          python=platform.python_version(), numpy=np.__version__,
                          arch=platform.machine(), kernel=fft.kernel, math_build=axon.math_build_id,
                          runtime_build=axon.runtime_build_id,
                          script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),
          flush=True)
    try:
        for seq, line in enumerate(sys.stdin):
            require(line == f"{seq}\n" and seq < MAX_SAMPLES + size - 1, "unexpected request")
            start = now()
            value = temperature(int(mock.readline() if mock else THERMAL.read_text()))
            read = now()
            window[:-1] = window[1:]
            window[-1] = value
            fft.execute()
            np.abs(spectrum, out=amplitude)
            peak = int(np.argmax(ac)) + 1
            end = now()
            print(json.dumps(dict(seq=seq, mc=value, peak=peak, magnitude=amplitude.tolist(),
                                  read_ns=read-start, compute_ns=end-read), allow_nan=False),
                  flush=True)
    finally:
        if mock:
            mock.close()


def receive(stream, deadline):
    # Buffered readline can block indefinitely on a partial reply.
    line = bytearray()
    while len(line) < 8192:
        seconds = (deadline - now()) / 1e9
        if seconds <= 0 or not select.select([stream], [], [], seconds)[0]:
            raise TimeoutError("sensor response timed out")
        chunk = os.read(stream.fileno(), 8192 - len(line))
        require(chunk, "sensor stream closed")
        line.extend(chunk)
        if line.endswith(b"\n"):
            require(now() <= deadline, "late sensor response")
            return json.loads(line)
    raise ValueError("oversize sensor response")


def summary(doc):
    measured = doc["rows"][doc["device"]["size"] - 1:]
    result = {}
    for metric in ("read_ns", "compute_ns", "rtt_ns"):
        times = sorted(row[metric] for row in measured)
        result[metric] = {f"p{p}": times[(p*len(times)-1)//100] for p in (50, 95, 99, 100)}
    return result


def validate(doc):
    import numpy as np

    require(doc["digest"] == digest(doc), "digest mismatch")
    info, rows, count = doc["device"], doc["rows"], doc["samples"]
    n = info["size"]
    require(info["schema"] == SCHEMA and info["source"] in (str(THERMAL), "fixture"),
            "unknown sensor")
    require(type(n) is int and n in (64, 128) and type(count) is int and 1 <= count <= MAX_SAMPLES
            and len(rows) == n - 1 + count, "invalid window or count")
    require(type(doc["timeout_ns"]) is int and doc["timeout_ns"] > 0, "invalid timeout")
    window = np.zeros(n)
    for i, row in enumerate(rows):
        require(type(row["seq"]) is int and row["seq"] == i, "missing or reordered sample")
        require(all(type(row[k]) is int and row[k] >= 0 for k in ("read_ns", "compute_ns", "rtt_ns"))
                and 0 < row["read_ns"] + row["compute_ns"] <= row["rtt_ns"] <= doc["timeout_ns"],
                "inconsistent timing")
        window[:-1] = window[1:]
        window[-1] = temperature(row["mc"])
        ref = np.abs(np.fft.rfft(window))
        mag, peak = row["magnitude"], row["peak"]
        require(len(mag) == n//2+1 and all(type(x) in (int, float) and x >= 0 for x in mag),
                "invalid spectrum")
        # Bound roundoff by the input norm, including a large DC offset.
        tol = 64 * np.finfo(float).eps * max(1., np.abs(window).sum())
        require(np.max(np.abs(mag-ref)) <= tol, f"spectrum mismatch at {i}")
        require(type(peak) is int and 1 <= peak <= n//2 and mag[peak] == max(mag[1:])
                and max(ref[1:]) - ref[peak] <= 2*tol, f"peak mismatch at {i}")
    require(doc["summary_ns"] == summary(doc), "summary mismatch")


def measure(command, count, timeout):
    require(command and 1 <= count <= MAX_SAMPLES and math.isfinite(timeout) and 0 < timeout <= 300,
            "use --samples 1..4096 --timeout 0..300 -- COMMAND")
    timeout_ns = int(timeout * 1e9)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            info = receive(proc.stdout, now() + timeout_ns)
            n = info["size"]
            require(info["schema"] == SCHEMA and type(n) is int and n in (64, 128),
                    "invalid sensor handshake")
            require(info["script_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "client and device scripts differ")
            rows = []
            for seq in range(n - 1 + count):
                start = now()
                proc.stdin.write(f"{seq}\n".encode())
                proc.stdin.flush()
                row = receive(proc.stdout, start + timeout_ns)
                row["rtt_ns"] = now() - start
                require(row["seq"] == seq, "unexpected sensor response")
                rows.append(row)
            proc.stdin.close()
            require(proc.wait(timeout=timeout) == 0, "sensor process failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    doc = dict(device=info, samples=count, timeout_ns=timeout_ns, rows=rows)
    doc["summary_ns"] = summary(doc)
    doc["digest"] = digest(doc)
    validate(doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true", help="read sequence numbers from stdin")
    mode.add_argument("--check", type=Path, help="replay recorded samples with NumPy")
    parser.add_argument("--size", choices=(64, 128), type=int, default=64)
    parser.add_argument("--fixture", type=Path, help="server only, one millidegree integer per request")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--timeout", type=float, default=15, help="seconds per response")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND [ARGS...]")
    args = parser.parse_args()
    if args.serve:
        serve(args.size, args.fixture)
    elif args.check:
        doc = json.loads(args.check.read_text())
        validate(doc)
        print(json.dumps(dict(source=doc["device"]["source"], samples=doc["samples"],
                              summary_ns=doc["summary_ns"])))
    else:
        command = args.command
        if command[:1] == ["--"]:
            command = command[1:]
        print(json.dumps(measure(command, args.samples, args.timeout), allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError,
            OverflowError, subprocess.SubprocessError) as exc:
        sys.exit(f"benchmark_sensor: {exc}")
