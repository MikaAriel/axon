"""Offline feasibility check only. No driver calls or runtime kernel registration."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def check():
    # The compiler may run in another process. Isolate its target and caches.
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    @triton.jit
    def axon_bias_relu(x, bias, y):
        offsets = tl.program_id(0) * 64 + tl.arange(0, 64)
        val = tl.load(x + offsets) + tl.load(bias + tl.arange(0, 64))
        tl.store(y + offsets, tl.maximum(val, 0.0))

    records = {}
    for arch in (70, 75):
        record = records[f"sm_{arch}"] = dict(executed=False, runtime_enabled=False)
        for warps in (1, 2):
            try:
                source = ASTSource(axon_bias_relu, signature=dict(x="*fp32", bias="*fp32", y="*fp32"))
                kernel = triton.compile(source, target=GPUTarget("cuda", arch, 32),
                                        options={"num_warps": warps, "num_stages": 1})
                image = kernel.asm["cubin"]
                if (f".target sm_{arch}" not in kernel.asm["ptx"] or
                        not image.startswith(b"\x7fELF") or b"axon_bias_relu" not in image):
                    raise ValueError("unexpected compiler output")
                result = dict(compiled=True, bytes=len(image), sha256=hashlib.sha256(image).hexdigest())
            except Exception as exc:
                # Avoid publishing toolchain paths or command lines.
                result = dict(compiled=False, error=type(exc).__name__)
            record[f"warps_{warps}"] = result
    return dict(triton=triton.__version__, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                kernel="fp32_bias_relu_64", targets=records)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        os.environ.update(CUDA_VISIBLE_DEVICES="", TRITON_CACHE_DIR=root, TRITON_HOME=root)
        print(json.dumps(check(), indent=2))
