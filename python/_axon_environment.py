"""Shared Python benchmark identity. Raw per-boot values and library paths stay local."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import sys
import sysconfig


def get_boot_token():
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_bytes().strip()
    except OSError:
        return None
    return hashlib.sha256(value).hexdigest() if value else None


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
    try:
        for row in Path("/proc/cpuinfo").read_text().splitlines():
            if row.partition(":")[0].strip() == "model name":
                cpu = row.partition(":")[2].strip()
                break
    except OSError:
        pass
    return dict(
        cpu_model=cpu, arch=platform.machine(), kernel_release=platform.release(),
        allowed_cpus=sorted(os.sched_getaffinity(0)),
        python_implementation=sys.implementation.name, python_version=platform.python_version(),
        byteorder=sys.byteorder, python_minor=f"{sys.version_info.major}.{sys.version_info.minor}",
        soabi=sysconfig.get_config_var("SOABI"), numpy=np.__version__,
        hardware_key=getattr(axon, "hardware_key", ""),
        runtime_build_id=getattr(axon, "runtime_build_id", ""), math_build_id=axon.math_build_id,
        extension_sha256=hashlib.sha256(Path(axon.__file__).read_bytes()).hexdigest(),
        blas_inspected=pools is not None, blas=blas, layout="C")


def provider_identity(plan):
    """Bind a vendor measurement to both the AXON adapter and the library it resolved."""
    if plan.provider == "axon":
        return None
    import json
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
