"""Repeat the existing packed square callable at two controlled page offsets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import benchmark_cpu_boundary as collector


def main():
    import axon
    import json
    import numpy as np
    import os
    from unittest.mock import patch

    seed = int(sys.argv[1])
    original_rng = np.random.default_rng
    # Output and both input arrays are created before setup starts. Restore
    # NumPy immediately after allocating the output, before the first timer.
    def allocate(shape, dtype):
        size = int(np.prod(shape))*dtype.itemsize
        raw = np.empty(size+4096, np.uint8)
        start = (offset - raw.ctypes.data) % 4096
        result = raw[start:start+size].view(dtype).reshape(shape)
        offsets.append(result.ctypes.data % 4096)
        return result

    class Integers(np.ndarray):
        def astype(self, dtype):
            result = allocate(self.shape, dtype)
            result[...] = self
            return result

    class Inputs:
        def __init__(self, seed):
            self.rng = original_rng(seed)

        def integers(self, *args, **kwargs):
            return self.rng.integers(*args, **kwargs).view(Integers)

    def output(ref):
        result = allocate(ref.shape, ref.dtype)
        rng_hook.stop()
        output_hook.stop()
        return result

    for bits in (32, 64):
        for offset in ((0, 16) if seed % 2 == 0 else (16, 0)):
            for mode in collector.MODES:
                offsets = []
                rng_hook = patch.object(np.random, "default_rng", Inputs)
                output_hook = patch.object(np, "empty_like", output)
                rng_hook.start()
                output_hook.start()
                try:
                    data = collector.measure("square", bits, mode, 1000, False, seed, "fresh")
                finally:
                    output_hook.stop()
                    rng_hook.stop()
                if offsets != [offset]*3 or data["alignment"] != offsets:
                    raise ValueError("wrong address control")
                print(json.dumps(dict(**data, page_offsets=offsets, schema=1,
                      extension=collector.sha(axon.__file__), script=collector.sha(collector.__file__),
                      runtime=collector.sha(Path(axon.__file__).with_name("_axon_runtime.py")),
                      python=sys.version.split()[0], numpy=np.__version__,
                      threads={k: os.environ[k] for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")},
                      affinity=sorted(os.sched_getaffinity(0)), scheduler=os.sched_getscheduler(0))))


if __name__ == "__main__":
    main()
