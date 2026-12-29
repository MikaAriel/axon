"""Verify native session identities directly against the original Python API."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import axon_adaptive


def compare(binary, binding):
    args = [binding["graph"], *binding["shape"], binding["calls"],
            *(binding[k] for k in ("workload", "device", "driver", "abi", "topology"))]
    proc = subprocess.run([binary, "--key", *map(str, args)], text=True, capture_output=True)
    try:
        expected = axon_adaptive.workload_key(**binding)
    except ValueError:
        if proc.returncode != 1:
            raise AssertionError("native key accepted invalid identity or crashed")
    else:
        proc.check_returncode()
        if proc.stdout != expected + "\n":
            raise AssertionError((proc.stdout, expected))


def main(binary):
    binding = dict(app="inference.session", graph="a"*64, dtype="f32", shape=[3, 5],
                   workload="solo", device="cpu", driver="native", abi="v1",
                   topology="local", calls=128, version=1)
    for changes in (
        {}, dict(shape=[5, 3]), dict(graph="bc"*32), dict(calls=2**63-1), dict(workload="b"*512),
        dict(device='gpu "A"'), dict(abi="one\\two"), dict(topology=" [2,3] "), dict(driver="v2"),
        dict(graph="x"*64), dict(shape=[0, 3]), dict(calls=0), dict(calls=2**63), dict(device=""),
        dict(driver=" UnKnoWN "), dict(topology="none"), dict(abi="n/a"), dict(workload="s"*513),
    ):
        compare(binary, binding | changes)


if __name__ == "__main__":
    main(sys.argv[1])
