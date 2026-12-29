"""Compile the embedded CUDA operators offline. Does not create a device context."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compile_image(lib, source, arch):
    program = ct.c_void_p()

    def call(name, *args):
        code = getattr(lib, "nvrtc" + name)(*args)
        if code:
            raise RuntimeError(f"nvrtc{name} failed ({code}) for {arch}")

    call("CreateProgram", ct.byref(program), source, b"cuda_ops.cu", 0, None, None)
    try:
        options = (ct.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture={arch}".encode())
        try:
            call("CompileProgram", program, len(options), options)
        except RuntimeError as exc:
            size = ct.c_size_t()
            call("GetProgramLogSize", program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            call("GetProgramLog", program, log)
            raise RuntimeError(log.value.decode(errors="replace")) from exc
        size = ct.c_size_t()
        call("GetCUBINSize", program, ct.byref(size))
        cubin = ct.create_string_buffer(size.value)
        call("GetCUBIN", program, cubin)
        if not cubin.raw.startswith(b"\x7fELF") or b"rows32\0" not in cubin.raw:
            raise RuntimeError(f"missing FP32 row kernel for {arch}")
        return dict(bytes=size.value, sha256=hashlib.sha256(cubin.raw).hexdigest())
    finally:
        call("DestroyProgram", ct.byref(program))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvrtc", help="CUDA 12.x libnvrtc.so.12")
    args = parser.parse_args()
    lib = ct.CDLL(args.nvrtc)
    major, minor = ct.c_int(), ct.c_int()
    if lib.nvrtcVersion(ct.byref(major), ct.byref(minor)) or major.value != 12:
        parser.error("this offline compatibility check requires NVRTC 12.x")
    enum = (ROOT / "include/axon/abi/operators.h").read_text().split("enum axon_cuda_op {", 1)[1].split("};", 1)[0]
    source = ("enum axon_cuda_op {" + enum + "};\n").encode() + (ROOT / "src/cuda_ops.cu").read_bytes()
    print(json.dumps(dict(nvrtc=f"{major.value}.{minor.value}", execution=False,
                          images={arch: compile_image(lib, source, arch) for arch in ("sm_70", "sm_75")})))
