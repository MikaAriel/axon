#!/usr/bin/env python3
"""Validate adaptive-20261228 device/*.json and pcie/*.jsonl. Print pooled CSV.

First is one observation per route per session after shared Slot setup. Setup +
first combines observations rather than measuring repeated application startup.
Warm time includes event completion and any GPU consumer, excluding host
byte checks. CPU time is thread CPU time. Reuses verify_pcie paired criteria.
The optional --activity mode verifies saved CUPTI joins in a separate run.
Neither mode reruns payload verification or requires a CUDA driver.
"""
import argparse
from array import array
import csv
import json
from pathlib import Path
import re
import sys

from verify_pcie import Arm, SESSIONS, rank, require, summarize, unique

SIZES = (4, 4096, 65536, 1048576, 4194304)
# Strict receipt schema for this archive, not a policy for other machines.
DEVICES = {"a4000": ("NVIDIA RTX A4000", 86),
           "blackwell": ("NVIDIA RTX PRO 4000 Blackwell", 120),
           "gb10": ("NVIDIA GB10", 121)}


def fields(row, names):
    require(type(row) is dict and row.keys() == set(names.split()), "missing or unexpected fields")


def number(value, minimum=0):
    return type(value) is int and minimum <= value < 2**63


def read(path, limit):
    require(path.is_file() and not path.is_symlink(), "missing regular capture")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(0 < len(raw) <= limit, "invalid capture length")
    return raw.decode("ascii")


def inventory(label, data):
    fields(data, "schema hardware gpu")
    hw, gpu = data["hardware"], data["gpu"]
    fields(hw, "schema hardware_key runtime_build math_build arch abi model")
    fields(gpu, "model driver device_token topology link_width link_speed bar1_free bar1_total "
                "vram_free vram_total")
    topo = gpu["topology"]
    fields(topo, "bus_token numa_node local_cpulist max_link_width max_link_speed")
    arm = label == "gb10"
    require(data["schema"] == "axon.adaptive.device.1" and hw["schema"] == "axon.inspect.v1" and
            hw["arch"] == ("aarch64" if arm else "x86_64") and hw["abi"] == "lp64" and
            hw["model"] == ("implementer 0x41 part 0xd85" if arm else "Intel(R) Xeon(R) w3-2423"),
            "hardware identity mismatch")
    require(gpu["model"] == DEVICES[label][0] and
            gpu["driver"] == ("580.196.07" if arm else "620.73.04"), "driver or model mismatch")
    require(all(re.fullmatch("[0-9a-f]{64}-Release", hw[k]) for k in ("runtime_build", "math_build"))
            and (hw["hardware_key"] == "" if arm else re.fullmatch("[0-9a-f]{16}", hw["hardware_key"]))
            and all(re.fullmatch("[0-9a-f]{64}", token)
                    for token in (gpu["device_token"], topo["bus_token"])), "invalid identity token")
    require(topo["local_cpulist"] == ("0-19" if arm else "0-11") and
            topo["numa_node"] == ("-1" if arm else "0"), "unexpected NUMA observation")
    for space in ("bar1", "vram"):
        free, total = gpu[space+"_free"], gpu[space+"_total"]
        if arm:
            require(free is None and total is None, "unavailable UMA counter must remain unknown")
        else:
            require(number(free) and number(total, 1) and free <= total and
                    free % (1 << 20) == total % (1 << 20) == 0, "bad counter or units")
    def speed(value):
        require(re.fullmatch(r"(2\.5|5\.0|8\.0|16\.0|32\.0|64\.0) GT/s PCIe", value),
                "bad link speed")
        return float(value.split()[0])
    require(speed(gpu["link_speed"]) <= speed(topo["max_link_speed"]) and
            gpu["link_width"] in ("1", "2", "4", "8", "16") and
            topo["max_link_width"] == "16", "inconsistent link")
    return gpu


def header_keys(label, header, session):
    fields(header, "device driver headers session mode cpu cc setup_ns gdr_setup_ns gdr gdr_ready "
                   "batch mapped avx2 avx512 movdir64b")
    for k in ("driver", "headers", "session", "cpu", "cc", "setup_ns", "gdr_setup_ns"):
        require(number(header[k], 0 if k in ("cpu", "gdr_setup_ns") else 1), "bad header value")
    require(header["session"] == session and header["mode"] == "adaptive" and
            type(header["device"]) is str and 1 <= len(header["device"]) <= 128 and
            header["gdr_setup_ns"] <= header["setup_ns"] and type(header["gdr"]) is str and
            header["gdr_ready"] is (header["gdr"] == "ready") and header["batch"] is False
            and all(type(header[k]) is bool for k in ("mapped","avx2","avx512","movdir64b")),
            "bad adaptive header")
    if label is not None:
        check_fixture(label, header)
    paths = ("staged", "pinned") + (("mapped",) if header["mapped"] else ())
    return {(direction, size, path) for size in SIZES for direction in ("h2d","d2h","ping")
            for path in paths + (("gdr",) if header["gdr_ready"] and size <= 65536
                                 and direction != "d2h" else ())}


def check_fixture(label, header):
    model, cc = DEVICES[label]
    arm = label == "gb10"
    require(header["device"] == model and header["cc"] == cc and
            header["cpu"] in (range(16,20) if arm else range(2,6)), "capture identity mismatch")
    require((header["driver"],header["headers"]) == ((13000,13000) if arm else (13050,12060)),
            "unexpected API version")
    require(header["gdr_setup_ns"] <= header["setup_ns"] and
            header["gdr"] == ("gdrcopy_disabled" if arm else "ready") and
            header["gdr_ready"] is (not arm) and header["mapped"] is True and
            header["batch"] is False and all(header[k] is (not arm)
                                             for k in ("avx2","avx512","movdir64b")),
            "unexpected route or capability flag")


def parse(label, session, lines):
    header = json.loads(next(lines), object_pairs_hook=unique)
    keys = header_keys(label, header, session)
    arms = {}
    for line in lines:
        obj = json.loads(line, object_pairs_hook=unique)
        fields(obj, "direction path bytes verified samples")
        key = obj["direction"], obj["bytes"], obj["path"]
        require(number(key[1]) and key in keys and key not in arms, "bad or duplicate arm")
        samples = obj["samples"]
        n = 129 if key[1] <= 65536 else 33
        require(type(samples) is list and number(obj["verified"]) and
                obj["verified"] == len(samples) == n, "bad count")
        for s in samples:
            require(type(s) is list and len(s) == 3 and all(number(v,1) for v in s) and
                    s[0] <= s[1], "invalid timing")
        submit, complete, cpu = zip(*samples[1:])
        first = samples[0][1]
        arms[key] = Arm(first, header["setup_ns"] + first, array("Q",submit),
                        array("Q",sorted(complete)), array("Q",cpu))
    require(arms.keys() == keys, "missing arms")
    return header, arms


def records(root):
    inputs, snapshots = root/"pcie", root/"device"
    require({p.name for p in inputs.glob("*.jsonl")} ==
            {f"pcie-{n}-{i}.jsonl" for n in DEVICES for i in SESSIONS}, "wrong session set")
    require({p.name for p in snapshots.glob("*.json")} ==
            {f"device-{n}.json" for n in DEVICES} | {"device-cpu.json"}, "wrong inventory set")
    identities = set()
    for label in DEVICES:
        raw = read(snapshots/f"device-{label}.json",4096)
        gpu = inventory(label,json.loads(raw,object_pairs_hook=unique))
        identities.update((gpu["device_token"],gpu["topology"]["bus_token"]))
        sessions, headers = {}, []
        for i in SESSIONS:
            lines = read(inputs/f"pcie-{label}-{i}.jsonl",256*1024).splitlines()
            h, sessions[i] = parse(label,i,iter(lines))
            headers.append(h)
        setup = sorted(h["setup_ns"] for h in headers)
        for row in summarize((label,"adaptive"),sessions):
            del row["p999_ns"]  # At most 384 samples per condition.
            key = row["direction"],row["bytes"],row["path"]
            arms = [sessions[i][key] for i in SESSIONS]
            row.update(first_n=len(arms), first_max_ns=max(a.first for a in arms),
                       setup_p50_ns=rank(setup,500), setup_max_ns=setup[-1],
                       setup_first_max_ns=max(a.setup_first for a in arms),
                       submit_p99_ns=rank(sorted(v for a in arms for v in a.submit),990),
                       cpu_p99_ns=rank(sorted(v for a in arms for v in a.cpu),990),
                       verified=row["n"]+len(arms),
                       session_cpus="|".join(str(h["cpu"]) for h in headers))
            yield row
    require(len(identities) == 2*len(DEVICES), "duplicate hardware token")



def activity(label, data):
    """Reconstruct external ID -> API -> GPU joins for this isolated RowPlan."""
    fields(data, "status clock sdk runtime correct cpu_api_calls linked_kernels linked_external "
                 "linked_h2d linked_d2h plan_h2d plan_d2h host_correlation host_dropped "
                 "host_duration_ns captured overflow vendor_dropped refused_buffers invalid "
                 "errors records")
    require(all(number(v) for k, v in data.items() if k not in ("clock", "status", "records"))
            and data["status"] == "verified" and data["clock"] == "cupti_relative_ns"
            and data["correct"] == data["host_correlation"] == 1 and data["host_duration_ns"]
            and data["sdk"] == data["runtime"] == (130001 if label == "gb10" else 26)
            and not any(data[k] for k in ("host_dropped", "overflow", "vendor_dropped",
                                          "refused_buffers", "invalid", "errors")), "invalid capture")
    events = data["records"]
    require(type(events) is list and 0 < len(events) == data["captured"] <= 4096, "invalid count")
    api, external, gpu = {}, set(), []
    for event in events:
        require(type(event) is list and len(event) == 11 and all(map(number, event)), "bad event")
        kind, cid, rid, cb, direction, device, stream, start, end, size, operation = event
        require(cid and kind <= 4 and end >= start and not device, "bad id or timestamp")
        if kind == 4:
            require(operation == 1 and not any(event[2:10]) and cid not in external, "bad operation")
            external.add(cid)
        elif kind in (0, 1):
            require(cb and not (rid or direction or stream or size or operation)
                    and cid not in api, "bad CPU API record")
            api[cid] = kind
        else:
            require(not (operation or cb) and end > start, "invalid GPU activity")
            if kind == 3:
                require(not (direction or size or rid), "invalid kernel")
            else:
                require((direction, size) in ((1, 1024), (2, 2048)), "wrong copy size")
            gpu.append(event)
    require(api.keys() == external and len(api) == data["cpu_api_calls"] == data["linked_external"]
            and len(gpu) == 2 + data["linked_kernels"] > 2, "unmatched records")
    gpu.sort(key=lambda r: r[7])
    require([e[4] for e in gpu] == [1] + [0] * (len(gpu)-2) + [2]
            and len({e[6] for e in gpu}) == 1
            and all(a[8] <= b[7] for a, b in zip(gpu, gpu[1:])), "bad single stream timeline")
    for e in gpu:
        if e[0] == 3:
            require(e[1] in api, "orphan kernel")
        else:
            require(api.get(e[1]) == 1 and (not e[2] or api.get(e[2]) == 0), "orphan copy")
    require(gpu[0][9] == data["linked_h2d"] == data["plan_h2d"] and
            gpu[-1][9] == data["linked_d2h"] == data["plan_d2h"], "mismatched plan")
    return dict(device=label, sdk=data["sdk"], captured=len(events), cpu_api_calls=len(api),
                external=len(external), kernels=len(gpu)-2, h2d_bytes=gpu[0][9],
                d2h_bytes=gpu[-1][9], host_duration_ns=data["host_duration_ns"],
                h2d_ns=gpu[0][8]-gpu[0][7], d2h_ns=gpu[-1][8]-gpu[-1][7],
                kernel_sum_ns=sum(e[8]-e[7] for e in gpu[1:-1]))


def activities(root):
    directory = root / "activity"
    require({p.name for p in directory.glob("*.json")} ==
            {f"activity-{d}.json" for d in DEVICES}, "wrong activity set")
    for label in DEVICES:
        raw = read(directory / f"activity-{label}.json", 256 * 1024)
        yield activity(label, json.loads(raw, object_pairs_hook=unique))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--activity", action="store_true", help="check isolated CUPTI diagnostics")
    args = parser.parse_args()
    try:
        table = list((activities if args.activity else records)(args.directory))
    except (ValueError, KeyError, TypeError, OSError, StopIteration, RecursionError):
        parser.error("invalid adaptive device, PCIe or CUPTI capture")
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
