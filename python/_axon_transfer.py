"""Exact host-transfer rules. These can never select a device or a CUDA kernel."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import stat

from _axon_gpu import (digest, host_conditions, identity, libraries, positive, seal,
                       valid_digest)

INSTALL = "axon.host-transfer.install"
REVISION = 1
DEFAULT = ("whole", 0)
MAX_BYTES = 1 << 20


def require(ok, reason="invalid transfer policy"):
    if not ok:
        raise ValueError(reason)


def directory():
    custom = os.environ.get("AXON_TRANSFER_PROFILE_DIR")
    return Path(custom) if custom else Path.home() / ".local/share/axon/gpu/transfers/installed"


def _topology(cuda):
    """Query the CUDA ordinal, including CUDA_VISIBLE_DEVICES remapping."""
    import ctypes
    from _axon_gpu import _mapped_library
    if cuda["integrated"]:
        return {"integrated": True}
    bus = ctypes.create_string_buffer(32)
    driver = _mapped_library("cuda")
    require(driver and driver.cuDeviceGetPCIBusId(bus, len(bus), cuda["device"]) == 0,
            "cannot resolve CUDA PCI bus")
    root = Path("/sys/bus/pci/devices") / bus.value.decode("ascii").lower()
    # Current speed varies with idle power states. Match link capacity.
    return {name: (root / name).read_text().strip()
            for name in ("numa_node", "local_cpulist", "max_link_width", "max_link_speed")}


@lru_cache(maxsize=1)
def source_id():
    return digest({name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                   for name in ("_axon_transfer.py", "_axon_gpu.py", "_axon_runtime.py",
                                "_axon_policy.py", "_axon_resident.py", "_axon_streaming.py")})


@lru_cache(maxsize=1)
def extension_id():
    import axon
    checksum = sha256()
    with Path(axon.__file__).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def environment(rt):
    ctx = rt.cuda
    info = json.loads(ctx.diagnostics())["cuda"]
    gpu = identity(ctx)
    versions = libraries()
    require(valid_digest(gpu["driver"]) and len(versions["cublas"]) == 3 and
            positive(versions["cublaslt"]), "incomplete driver or BLAS identity")
    hardware = rt._hardware()
    return dict(gpu=gpu, libraries=versions, host=host_conditions(), source=source_id(),
                extension=extension_id(), cpu={k: hardware[k] for k in ("model", "hardware_key", "numa_nodes", "core_groups")},
                kernel=platform.release(), page=os.sysconf("SC_PAGE_SIZE"),
                engines=info["async_engines"], topology=_topology(info))


def key(rt, matrices, *, mode, slots, expected_calls, ownership="snapshot", output="caller"):
    """Current observations cover one writable packed template and two resident weights."""
    import numpy as np
    require(mode in ("chained", "replay") and type(slots) is int and slots == 1
            and positive(expected_calls) and len(matrices) == 3 and ownership == "snapshot"
            and output in ("caller", "private"))
    x, a, b = matrices
    require(type(x) is np.ndarray and x.ndim == 2 and x.dtype in (np.float32, np.float64)
            and x.flags.aligned and x.flags.c_contiguous and x.flags.writeable
            and not isinstance(a, np.ndarray) and not isinstance(b, np.ndarray) and a is not b
            and a.dtype == b.dtype == x.dtype and a.shape[0] == x.shape[1]
            and b.shape[0] == a.shape[1])
    return dict(shape=[*x.shape, a.shape[1], b.shape[1]], bits=8*x.itemsize,
                upload=x.nbytes, download=x.shape[0]*b.shape[1]*x.itemsize,
                ownership=ownership, output=output, mode=mode, slots=slots, calls=expected_calls,
                policy=rt.policy, budget=list(rt._budgets), host_limit=rt.memory_limit)


def check_key(k):
    m, n, h, width = k["shape"]
    bits = k["bits"]
    require(all(map(positive, (m, n, h, width, bits, k["calls"], k["host_limit"])))
            and bits in (32, 64) and k["slots"] == 1 and k["policy"] in ("auto", "throughput")
            and k["ownership"] == "snapshot" and k["output"] in ("caller", "private")
            and k["mode"] in ("chained", "replay")
            and k["upload"] == m*n*(bits//8) and k["download"] == m*width*(bits//8)
            and len(k["budget"]) == 2 and all(type(b) is int and b >= 0 for b in k["budget"]))


def check_candidate(k, route, tile):
    check_key(k)
    require(route == ("tile_in" if k["output"] == "caller" else "tile_private")
            and type(tile) is int and 4096 <= tile <= 16 << 20 and tile % 4096 == 0
            and tile < k["upload"])


def validate(table):
    """Installed receipts bind each rule to its exact device, source and reviewed boots."""
    require(table["schema"] == INSTALL and type(table["revision"]) is int
            and table["revision"] == REVISION and table["fingerprint"] == seal(table)["fingerprint"]
            and valid_digest(table["environment"]) and isinstance(table["rules"], list)
            and 0 < len(table["rules"]) <= 256)
    decisions = {}
    for r in table["rules"]:
        k = r["key"]
        check_candidate(k, r["route"], r["tile_bytes"])
        require(k["calls"] >= 1000 and r["route"] == "tile_in")
        boots = r["boots"]
        require(3 <= len(boots) <= 64 and len(set(boots)) == len(boots)
                and all(map(valid_digest, boots)))
        records = r["observations"] + [r["audit"]]
        require(len(records) == len(boots)+1 and len(set(records)) == len(records)
                and all(map(valid_digest, records)) and valid_digest(r["tools"]))
        require(digest(r["proof"]) == r["binding"] and r["proof"] == dict(
            environment=table["environment"], decision=digest([k, r["route"], r["tile_bytes"]]),
            boots=boots, records=records, tools=r["tools"]))
        code = digest(k)
        require(code not in decisions)
        decisions[code] = r["route"], r["tile_bytes"]
    return decisions


@lru_cache(maxsize=4)
def _decode(raw):
    table = json.loads(raw)
    return table["environment"], validate(table)


def read(path):
    with path.open("rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_BYTES)
        raw = handle.read(info.st_size+1)
    require(len(raw) == info.st_size)
    return raw


def select(rt, matrices, *, mode, slots, expected_calls, ownership="snapshot", output="caller"):
    """Resolve only during preparation. Missing or stale rules always preserve whole staging."""
    if (not rt._panel_enabled or rt.realtime or rt.deadline_us is not None or rt._only or
            rt.policy not in ("auto", "throughput") or rt.pool is not None):
        return (*DEFAULT, "disabled")
    try:
        root = directory()
        if not root.is_dir():
            return (*DEFAULT, "missing")
        k = key(rt, matrices, mode=mode, slots=slots, expected_calls=expected_calls,
                ownership=ownership, output=output)
        name = json.loads(rt.cuda.diagnostics())["cuda"]["device_key"]
        path = root / (str(name) + ".json")
        if not path.is_file():
            return (*DEFAULT, "missing")
        device, rules = _decode(read(path))
        candidate = rules.get(digest(k))
        if candidate is None:
            return (*DEFAULT, "unmatched")
        if digest(environment(rt)) != device:
            return (*DEFAULT, "environment_mismatch")
        return (*candidate, "reviewed")
    except (AttributeError, OSError, ValueError, RuntimeError, KeyError, IndexError,
            TypeError, OverflowError, RecursionError):
        return (*DEFAULT, "invalid")
