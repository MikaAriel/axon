#!/usr/bin/env python3
"""Require stable, distinct physical cores for every vCPU of a Linux QEMU/KVM VM."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from rt_network import parse_cpus, read


def snapshot(pid, count, root=Path("/")):
    """Read KVM threads by vCPU index, independent of task directory ordering."""
    tasks = root / "proc" / str(pid) / "task"
    found = {}
    for task in tasks.iterdir():
        try:
            name = read(task / "comm")
        except FileNotFoundError:  # Short-lived I/O threads can exit during enumeration.
            continue
        match = re.fullmatch(r"CPU ([0-9]+)/KVM", name)
        if not match:
            continue
        index = int(match[1])
        if index in found:
            raise ValueError(f"duplicate vCPU {index}")
        # stat fields 22 and 39 follow a parenthesised name which may contain spaces.
        stat = read(task / "stat")
        fields = stat.rpartition(")")[2].split()
        if not stat.startswith(f"{task.name} ({name}) ") or len(fields) < 37:
            raise ValueError(f"invalid stat for vCPU {index}")
        mask = re.search(r"^Cpus_allowed_list:[ \t]*(\S+)$", read(task / "status"), re.MULTILINE)
        if not mask:
            raise ValueError(f"missing CPU affinity for vCPU {index}")
        found[index] = dict(tid=int(task.name), start=int(fields[19]), last_cpu=int(fields[36]),
                            allowed=sorted(parse_cpus(mask[1])))
    if not 1 <= count <= 65536 or sorted(found) != list(range(count)):
        raise ValueError(f"expected vCPUs 0..{count - 1}, found {sorted(found)}")
    rows = [found[i] for i in range(count)]
    for row in rows:
        if len(row["allowed"]) != 1:
            continue
        cpu = row["allowed"][0]
        path = root / f"sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        row["siblings"] = sorted(parse_cpus(read(path)))
        if cpu not in row["siblings"]:
            raise ValueError(f"inconsistent topology for CPU {cpu}")
    return dict(pid=pid, vcpus=rows)


def conflicts(rows):
    """A shared mask permits contention even when last-CPU samples look distinct."""
    owners = {}
    problems = []
    for i, row in enumerate(rows):
        if len(row["allowed"]) != 1:
            problems.append(dict(reason="not_pinned", vcpu=i))
            continue
        cpu = row["allowed"][0]
        siblings = row["siblings"]
        overlap = {owners[k] for k in siblings if k in owners}
        for j in sorted(overlap):
            same = rows[j]["allowed"] == [cpu]
            problems.append(dict(reason="same_cpu" if same else "same_core", vcpus=[j, i]))
        for k in siblings:
            owners.setdefault(k, i)
    return problems


def guard(sample, command, interval=0.1, *, stdout=None):
    report = dict(status="unverified", checks=0, command_exit=None)

    def check(phase):
        report["phase"] = phase
        try:
            current = sample()
            report["checks"] += 1
            initial = report.setdefault("initial", current)
            problems = conflicts(current["vcpus"])
        except (OSError, ValueError) as exc:
            report.update(status="unverified", error=str(exc))
            return False
        if current["pid"] != initial["pid"]:
            problems.append(dict(reason="pid_changed"))
        if len(current["vcpus"]) != len(initial["vcpus"]):
            problems.append(dict(reason="vcpu_count_changed"))
        for i, (a, b) in enumerate(zip(initial["vcpus"], current["vcpus"])):
            if (a["tid"], a["start"]) != (b["tid"], b["start"]):
                problems.append(dict(reason="thread_changed", vcpu=i))
            if a["allowed"] != b["allowed"] or a.get("siblings") != b.get("siblings"):
                problems.append(dict(reason="placement_changed", vcpu=i))
        if problems:
            report.update(status="rejected", problems=problems)
            if phase != "before":
                report["observed"] = current
            return False
        report["status"] = "passed"
        return True

    if not check("before") or not command:
        return report
    try:
        with subprocess.Popen(command, stdout=stdout) as child:
            while True:
                try:
                    child.wait(timeout=interval)
                except subprocess.TimeoutExpired:
                    if check("during"):
                        continue
                    # Keep the first failure and allow benchmark cleanup to finish.
                    child.wait()
                else:
                    check("after")
                report["command_exit"] = child.returncode
                if child.returncode and report["status"] == "passed":
                    report["status"] = "command_failed"
                break
    except OSError as exc:
        report.update(status="command_failed", error=str(exc))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--vmid", type=int, help="Proxmox VM ID on this host")
    source.add_argument("--pid", type=int, help="QEMU process ID on this host")
    parser.add_argument("--vcpus", type=int, required=True, help="expected vCPU count, including housekeeping")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="optional benchmark after --")
    args = parser.parse_args()
    if not 1 <= args.vcpus <= 65536 or (args.pid if args.pid is not None else args.vmid) <= 0:
        parser.error("expected positive IDs and 1..65536 vCPUs")
    if args.command and (args.command[0] != "--" or len(args.command) == 1):
        parser.error("use -- followed by the command to run")
    command = args.command[1:]

    def sample():
        pid = args.pid
        if pid is None:
            pid = int(read(Path(f"/run/qemu-server/{args.vmid}.pid")))
            if pid <= 0:
                raise ValueError("invalid QEMU PID")
        return snapshot(pid, args.vcpus)

    report = guard(sample, command)
    print(json.dumps(report), file=sys.stderr if command else sys.stdout)
    rc = report["command_exit"]
    if rc:
        return rc if rc > 0 else 128 - rc
    return {"passed": 0, "rejected": 1}.get(report["status"], 2)


if __name__ == "__main__":
    sys.exit(main())
