"""Exercise the real C bridge in fresh dynamic-loader namespaces (Linux)."""

import ctypes as ct
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PROVIDERS = {"axon": 1, "openblas": 2, "onemkl": 3}
Ptr, Count = ct.c_void_p, ct.c_uint64


class Options(ct.Structure):
    _fields_ = (
        [(k, ct.c_uint32) for k in (
            "struct_size", "abi_version", "op", "precision", "provider",
            "kernel", "inplace", "axon_only", "vendor_threads", "slots",
        )]
        + [(k, Count) for k in ("m", "n", "k", "lda", "ldb")]
        + [("twiddles", Ptr), ("twiddle_count", Count)]
    )


def numpy_probe():
    if importlib.util.find_spec("numpy") is not None:
        import numpy as np
        x = np.arange(4, dtype=np.float32).reshape(2, 2)
        assert (x @ x).tolist() == [[2, 3], [6, 11]]


def probe(path, case, names):
    if case == "forward":
        numpy_probe()
    # Select our copy even if LD_LIBRARY_PATH contains another AXON build.
    ct.CDLL(str(path.with_name("libaxon_math.so")))
    lib = ct.CDLL(str(path))
    lib.axon_runtime_create_v1.argtypes = [Ptr, ct.POINTER(Ptr)]
    lib.axon_runtime_destroy_v1.argtypes = [Ptr]
    lib.axon_runtime_destroy_v1.restype = None
    lib.axon_numeric_create_v1.argtypes = [Ptr, ct.POINTER(Options), ct.POINTER(Ptr)]
    lib.axon_numeric_destroy_v1.argtypes = [Ptr]
    lib.axon_numeric_destroy_v1.restype = None
    lib.axon_numeric_execute_v1.argtypes = [Ptr, Ptr, Count, Ptr, Count, Ptr, Count]
    lib.axon_numeric_diagnostics_v1.argtypes = [Ptr]
    lib.axon_numeric_diagnostics_v1.restype = ct.c_char_p

    runtime, plans = Ptr(), {}
    assert lib.axon_runtime_create_v1(None, ct.byref(runtime)) == 0
    try:
        for name in names + ["axon", "auto"]:
            plan = Ptr()
            options = Options(ct.sizeof(Options), 1, 1, 32, PROVIDERS.get(name, 0),
                              vendor_threads=1, m=2, n=2, k=2)
            status = lib.axon_numeric_create_v1(runtime, ct.byref(options), ct.byref(plan))
            if ((case == "missing" and name in names) or
                    (case in ("interpose", "conflict") and name == "onemkl")):
                assert status == 6 and not plan, (case, name, status)
                continue
            assert status == 0 and plan, (case, name, status)
            plans[name] = plan
            report = json.loads(lib.axon_numeric_diagnostics_v1(plan))
            if name == "auto":
                if case == "missing":
                    assert report["provider"] == "axon", report
                if case in ("interpose", "conflict"):
                    assert report["provider"] != "onemkl", report
                continue
            assert report["provider"] == name, report
            if name != "axon":
                info = report["candidates"][name]
                module = path.with_name(f"libaxon_{name}.so")
                assert Path(info["path"]) == module and info["version"], info
                owner = Path(info["library"])
                if name == "openblas":
                    assert owner == module, info
                else:
                    assert owner.name.startswith("libmkl_intel_lp64.so"), info
    finally:
        lib.axon_runtime_destroy_v1(runtime)

    # Keep plans alive together through import and after runtime destruction.
    if case == "reverse":
        numpy_probe()
    try:
        matrix = ct.c_float * 4
        x = matrix(0, 1, 2, 3)
        for plan in list(plans.values()) * 2:
            y = matrix()
            assert lib.axon_numeric_execute_v1(plan, x, 4, x, 4, y, 4) == 0
            assert list(y) == [2, 3, 6, 11]
    finally:
        for plan in plans.values():
            lib.axon_numeric_destroy_v1(plan)


def run(path, compiler, names):
    def child(case, runtime=path, preload=None):
        env = os.environ.copy()
        if preload:
            env["LD_PRELOAD"] = str(preload)
        order = list(reversed(names)) if case == "reverse" else names
        print(case, order, flush=True)
        subprocess.run([sys.executable, "-B", __file__, "--child", runtime, case,
                        *order], env=env, check=True, timeout=30)

    child("forward")
    child("reverse")
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        for src in (path, path.with_name("libaxon_math.so")):
            shutil.copyfile(src, temp / src.name)
        child("missing", temp / path.name)
        for case, file, symbol in (
            ("interpose", "libinterpose.so", "cblas_sgemm"),
            ("conflict", "libmkl_rt.so.2", "mock_runtime"),
        ):
            # An intercepted call must never reach the trap. A second Intel
            # runtime must be rejected even without a colliding CBLAS symbol.
            subprocess.run([compiler, "-shared", "-fPIC", "-x", "c++", "-",
                            "-o", temp / file], text=True, check=True,
                           input=f'extern "C" void {symbol}() {{ __builtin_trap(); }}')
            child(case, preload=temp / file)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        probe(Path(sys.argv[2]), sys.argv[3], sys.argv[4:])
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2], list(filter(None, sys.argv[3:])))
