"""Opt-in accelerator companion for axon.inspect.v1. Never persists the GPU UUID."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET


def number(s):
    m = re.fullmatch(r"(\d+) MiB", s or "")
    return int(m[1]) * 1048576 if m else None


def accelerator(xml, root=Path("/sys/bus/pci/devices")):
    doc = ET.fromstring(xml)
    devices = doc.findall("gpu")
    if len(devices) != 1:
        raise ValueError("one explicit GPU required")
    gpu = devices[0]
    uid = gpu.findtext("uuid", "")
    pci = gpu.findtext("pci/pci_bus_id", "").lower()
    if not re.fullmatch(r"GPU-[\da-fA-F-]{36}", uid) or not re.fullmatch(
            r"[a-f0-9]{4,8}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]", pci):
        raise ValueError("missing stable GPU identity")
    dev = root / pci[-12:]
    def read(k):
        try:
            return (dev/k).read_text().strip()
        except OSError:
            return None
    topology = {k:read(k) for k in ("numa_node","local_cpulist","max_link_width","max_link_speed")}
    topology["bus_token"] = hashlib.sha256(pci.encode()).hexdigest()
    return dict(model=gpu.findtext("product_name"), driver=doc.findtext("driver_version"),
                device_token=hashlib.sha256(uid.encode()).hexdigest(), topology=topology,
                link_width=read("current_link_width"), link_speed=read("current_link_speed"),
                **{key+"_"+attr:number(gpu.findtext(node+"/"+attr))
                   for node,key in (("bar1_memory_usage","bar1"), ("fb_memory_usage","vram"))
                   for attr in ("free","total")})


def snapshot(binary, gpu):
    result = subprocess.run([str(binary.resolve()),"--inspect","--json"],check=True,
                            capture_output=True,timeout=30)
    h = json.loads(result.stdout)
    if h["schema"] != "axon.inspect.v1":
        raise ValueError("unrecognized CPU inventory")
    selected = None
    if gpu is not None:
        if not (gpu.isdigit() or re.fullmatch(r"GPU-[\da-fA-F-]{36}", gpu)):
            raise ValueError("one GPU index or UUID required")
        xml = subprocess.run(["nvidia-smi","-q","-x","-i",gpu],capture_output=True,timeout=10)
        if xml.returncode:
            raise ValueError("GPU query failed")
        selected = accelerator(xml.stdout)
    return dict(schema="axon.adaptive.device.1", gpu=selected, hardware={
        k:h[k] for k in ("schema","hardware_key","runtime_build","math_build","arch","abi","model")})


def link_profile(inventory, captures):
    """Offline companion, for inspection only. Model matching cannot attest physical identity."""
    from verify_adaptive_links import parse, read, SESSIONS, summarize, require, rank, unique

    device = json.loads(read(inventory, 4096), object_pairs_hook=unique)
    require(device["schema"] == "axon.adaptive.device.1" and type(device["gpu"]) is dict and
            len(captures) == 3, "GPU inventory and three sessions required")
    gpu = device["gpu"]
    require(re.fullmatch(r"[0-9a-f]{64}", gpu["device_token"]) and
            re.fullmatch(r"[0-9a-f]{64}", gpu["topology"]["bus_token"]), "missing device identity")
    header = None
    sessions, sources = {}, []
    for i, path in zip(SESSIONS, captures):
        raw = read(path, 256*1024)
        sources.append(hashlib.sha256(raw.encode("ascii")).hexdigest())
        info, sessions[i] = parse(None, i, iter(raw.splitlines()))
        stable = {k:info[k] for k in ("device", "cc", "driver", "headers", "gdr_ready", "mapped")}
        require(stable["device"] == gpu["model"] and header in (None, stable),
                "device, runtime or capability changed")
        header = stable
    rows = []
    for item in summarize(("local", "adaptive"), sessions):
        key = item["direction"], item["bytes"], item["path"]
        arms = [sessions[i][key] for i in SESSIONS]
        for field in ("device", "mode", "p999_ns"):
            del item[field]
        item.update(first_n=len(arms), first_max_ns=max(a.first for a in arms),
                    submit_p99_ns=rank(sorted(t for a in arms for t in a.submit), 990),
                    cpu_p99_ns=rank(sorted(t for a in arms for t in a.cpu), 990))
        rows.append(item)
    return dict(schema="axon.adaptive.links.1", inventory=device, capability=header,
                source_sha256=sources, observations=rows)
