"""Embed row kernels at build time using the toolkit's NVRTC shared library."""
import ctypes as ct
from pathlib import Path
import sys


def compile_ptx(library, source):
    lib = ct.CDLL(library)
    prog = ct.c_void_p()
    def call(name, *args):
        rc = getattr(lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name} failed ({rc})")

    major, minor = ct.c_int(), ct.c_int()
    call("nvrtcVersion", ct.byref(major), ct.byref(minor))
    arch = b"compute_75" if major.value >= 13 else b"compute_70"
    opts = (ct.c_char_p * 2)(b"--std=c++17", b"--gpu-architecture="+arch)
    call("nvrtcCreateProgram", ct.byref(prog), source, b"cuda_ops.cu", 0, None, None)
    try:
        size = ct.c_size_t()
        try:
            call("nvrtcCompileProgram", prog, len(opts), opts)
        except RuntimeError:
            call("nvrtcGetProgramLogSize", prog, ct.byref(size))
            buf = ct.create_string_buffer(size.value)
            call("nvrtcGetProgramLog", prog, buf)
            print(buf.value.decode(), file=sys.stderr)
            raise
        call("nvrtcGetPTXSize", prog, ct.byref(size))
        buf = ct.create_string_buffer(size.value)
        call("nvrtcGetPTX", prog, buf)
        return buf.value
    finally:
        call("nvrtcDestroyProgram", ct.byref(prog))


if __name__ == "__main__":
    library, header, source, output = sys.argv[1:]
    enum = Path(header).read_text().split("enum axon_cuda_op {", 1)[1].split("};", 1)[0]
    ptx = compile_ptx(library, ("enum axon_cuda_op {"+enum+"};\n").encode()+Path(source).read_bytes())
    Path(output).write_bytes(b'R"axonptx('+ptx+b')axonptx"\n')
