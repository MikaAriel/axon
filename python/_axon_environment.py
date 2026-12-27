"""Shared Python benchmark identity. Raw per-boot values and library paths stay local."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import sysconfig


def get_boot_token():
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_bytes().strip()
    except OSError:
        return None
    return hashlib.sha256(value).hexdigest() if value else None


def _arm_acpi_key(cpus, cpuinfo, root=Path("/sys")):
    """Python policy identity for Linux Arm systems booted via ACPI without a board DT."""
    if not cpus or not (root / "firmware/acpi").is_dir():
        return ""
    try:
        dmi = root / "class/dmi/id"
        board = [(dmi / name).read_text().strip() for name in ("sys_vendor", "product_name")]
        placeholders = {"", "unknown", "none", "na", "defaultstring", "systemproductname",
                        "systemmanufacturer", "tobefilledbyoem", "notspecified"}
        if any(re.sub("[^a-z0-9]", "", value.lower()) in placeholders for value in board):
            return ""
        features = {tuple(sorted(row.partition(":")[2].split())) for row in cpuinfo
                    if row.partition(":")[0].strip() == "Features"}
        if not features or any("asimd" not in flags for flags in features):
            return ""
        # A heterogeneous SoC can expose different core types under the same ISA.
        cores = []
        for cpu in cpus:
            midr = root / f"devices/system/cpu/cpu{cpu}/regs/identification/midr_el1"
            value = int(midr.read_text().strip(), 16)
            if not 0 < value >> 24 < 255 or not (value & 0xfff0):
                return ""
            cores.append((cpu, value))
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        if memory <= 0:
            return ""
    except (OSError, ValueError):
        return ""
    # DMI names may contain vendor-specific text. Only publish a digest.
    identity = ["linux-aarch64-acpi", board, cores, sorted(features), memory, platform.release()]
    return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:16]


def get_environment(axon, np):
    """Inspect the loaded extension and active BLAS backends without publishing paths."""
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        pools = None
    else:
        pools = threadpool_info()
    blas = [{key: p.get(key) for key in ("internal_api", "version", "num_threads", "architecture")}
            for p in pools or () if p.get("user_api") == "blas"]
    cpu = platform.processor()
    cpuinfo = []
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
        for row in cpuinfo:
            if row.partition(":")[0].strip() == "model name":
                cpu = row.partition(":")[2].strip()
                break
    except OSError:
        pass
    arch = platform.machine()
    cpus = sorted(os.sched_getaffinity(0))
    key = getattr(axon, "hardware_key", "")
    if (not key and arch == "aarch64" and sys.platform == "linux" and
            sysconfig.get_platform() == "linux-aarch64"):
        key = _arm_acpi_key(cpus, cpuinfo)
    return dict(
        cpu_model=cpu, arch=arch, kernel_release=platform.release(),
        allowed_cpus=cpus,
        python_implementation=sys.implementation.name, python_version=platform.python_version(),
        byteorder=sys.byteorder, python_minor=f"{sys.version_info.major}.{sys.version_info.minor}",
        soabi=sysconfig.get_config_var("SOABI"), numpy=np.__version__,
        hardware_key=key,
        runtime_build_id=getattr(axon, "runtime_build_id", ""), math_build_id=axon.math_build_id,
        extension_sha256=hashlib.sha256(Path(axon.__file__).read_bytes()).hexdigest(),
        blas_inspected=pools is not None, blas=blas, layout="C")


def provider_identity(plan):
    """Bind a vendor measurement to both the AXON adapter and the library it resolved."""
    if plan.provider == "axon":
        return None
    row = json.loads(plan.diagnostics())["candidates"][plan.provider]
    result = {"provider": plan.provider, "version": row["version"]}
    for key in ("path", "library"):
        path = Path(row[key])
        stat = path.stat()
        result[key + "_sha256"] = _binary_hash(path, stat.st_dev, stat.st_ino, stat.st_mtime_ns,
                                               stat.st_ctime_ns, stat.st_size)
    return result


@lru_cache(maxsize=16)
def _binary_hash(path, *identity):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()
