#!/usr/bin/env python3
"""Inspect VirtIO network queues, optionally move their IRQs for one timed trial."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time


def parse_cpus(text):
    values = set()
    for item in text.split(","):
        if not re.fullmatch(r"[0-9]+(-[0-9]+)?", item):
            raise ValueError("expected a CPU list such as 0,2-3")
        pair = item.split("-")
        first, last = int(pair[0]), int(pair[-1])
        if first > last or last >= 65536:
            raise ValueError("CPU range out of bounds")
        values.update(range(first, last + 1))
    return values


def mask(cpus):
    value = sum(1 << cpu for cpu in cpus)
    groups = [f"{value & 0xffffffff:08x}"]
    while value >> 32:
        value >>= 32
        groups.append(f"{value & 0xffffffff:08x}")
    return ",".join(reversed(groups))


def read(path):
    return path.read_text().strip()


def plan(interface, cpus, root=Path("/")):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,15}", interface) or interface in (".", ".."):
        raise ValueError("invalid interface")
    net = root / "sys/class/net" / interface
    device = (net / "device").resolve(strict=True)
    if not re.fullmatch(r"virtio[0-9]+", device.name):
        raise ValueError("only dedicated VirtIO queue IRQs are supported")
    targets = sorted(cpus)
    if not targets:
        raise ValueError("empty network CPU list")
    changes = {}
    pattern = re.compile(device.name + r"-(input|output)\.([0-9]+)")
    for entry in sorted((device.parent / "msi_irqs").iterdir()):
        irq = entry.name
        if not irq.isdecimal():
            raise ValueError("invalid IRQ directory")
        action = read(root / "sys/kernel/irq" / irq / "actions")
        match = pattern.fullmatch(action)
        if not match:
            if action == device.name + "-config":
                continue
            raise ValueError(f"unexpected or shared IRQ {irq} ({action})")
        path = root / "proc/irq" / irq / "smp_affinity_list"
        cpu = targets[int(match[2]) % len(targets)]
        changes[path] = (read(path), str(cpu))
    if not changes:
        raise ValueError("no dedicated RX or TX vectors")
    # Never enable software steering. Remove excluded CPUs from existing masks.
    for pattern in ("tx-*/xps_cpus", "rx-*/rps_cpus"):
        for path in sorted((net / "queues").glob(pattern)):
            old = read(path)
            value = int(old.replace(",", ""), 16)
            changes[path] = (old, mask(cpu for cpu in targets if value & (1 << cpu)))
    return changes


def matches(path, value):
    actual = read(path)
    if path.name == "smp_affinity_list":
        return parse_cpus(actual) == parse_cpus(value)
    return int(actual.replace(",", ""), 16) == int(value.replace(",", ""), 16)


def verify(changes):
    # Some virtual interrupt controllers apply a move on the next event.
    deadline = time.monotonic() + 2
    for path, (_, target) in changes.items():
        if not matches(path, target):
            raise RuntimeError(f"setting not retained on {path}")
        if path.name == "smp_affinity_list":
            effective = path.with_name("effective_affinity_list")
            while not matches(effective, target):
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"effective affinity did not change on {effective}")
                time.sleep(0.01)


@contextlib.contextmanager
def temporary(changes):
    restore = {}
    try:
        for path, (old, new) in changes.items():
            if not matches(path, old):
                raise RuntimeError(f"concurrent change on {path}")
            if not matches(path, new):
                restore[path] = old
                path.write_text(new + "\n")
        verify(changes)
        yield
        verify(changes)
    finally:
        failures = []
        for path, old in reversed(restore.items()):
            try:
                if not matches(path, old):
                    path.write_text(old + "\n")
                if not matches(path, old):
                    failures.append(str(path))
            except OSError as exc:
                failures.append(str(exc))
        if failures:
            raise RuntimeError(f"could not restore affinity {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", required=True)
    parser.add_argument("--cpus", required=True, type=parse_cpus, help="network CPU list")
    parser.add_argument("--seconds", type=int, default=0, help="0 inspects only, 1..3600 applies and restores")
    args = parser.parse_args()
    if not 0 <= args.seconds <= 3600 or not args.cpus <= os.sched_getaffinity(0):
        parser.error("expected 0..3600 seconds and allowed CPUs")
    changes = plan(args.interface, args.cpus)
    print(json.dumps({"changes": {str(p): v for p, v in changes.items()}}), flush=True)
    if args.seconds:
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGHUP, stop)
        with temporary(changes):
            print(json.dumps({"active_seconds": args.seconds}), flush=True)
            time.sleep(args.seconds)
        print(json.dumps({"restored": True}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyboardInterrupt) as error:
        sys.exit(f"rt_network: {error or 'interrupted'}")
