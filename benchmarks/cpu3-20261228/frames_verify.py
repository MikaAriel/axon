"""Validate paired snapshot-produced CPU frames without importing NumPy or AXON."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re


_REPO = Path(__file__).resolve().parents[2]
_COLLECTOR = _REPO / "tools/benchmark_cpu_frames.py"
_EXTENSION = "axon.cpython-312-x86_64-linux-gnu.so"
_MATH = "libaxon_math.so"
_TRIALS = {
    # stem, seed, rows, warm blocks, profile, final compute widths
    "s1-wheel": (13581, 1148550, 16, "off", [1024, 4096, 8192, 32768]),
    "s2-wheel": (13582, 1148550, 16, "off", [1024, 4096, 8192, 32768]),
    "s1-medium": (13581, 94240, 24, "off", [1024, 4096, 8192, 32768]),
    "s1-dual": (13581, 1148550, 32, "auto", [4096]),
}


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate frame JSON key")
    return result


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root: Path):
    """Return one row per mode. Quantiles and deadline counts exclude the cold call."""
    spec = importlib.util.spec_from_file_location("benchmark_cpu_frames", _COLLECTOR)
    frames = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frames)
    require = frames.require
    directory = root / "frames"
    expected = {f"{group}-{role}" for group in _TRIALS for role in ("base", "final")}
    require({p.stem for p in directory.glob("*.json")} == expected, "wrong frame trial set")
    common = {
        _COLLECTOR.name: _digest(_COLLECTOR),
        "axon_frames.py": _digest(_REPO / "python/axon_frames.py"),
    }
    helpers = {"final": {name: _digest(_REPO / "python" / name)
                         for name in ("_axon_runtime.py", "_axon_policy.py")}}
    builds, signatures, rows = {}, {}, []
    for group, (seed, height, blocks, profile, widths) in _TRIALS.items():
        build = "dual" if group.endswith("-dual") else "wheel"
        for role in ("base", "final"):
            trial = f"{group}-{role}"
            doc = json.loads((directory / f"{trial}.json").read_bytes(), object_pairs_hook=_unique)
            tiles = widths if role == "final" else []
            require((doc["seed"], doc["rows"], doc["blocks"], doc["profile"], doc["compute_tiles"])
                    == (seed, height, blocks, profile, tiles)
                    and doc["affinity"] == [26] and doc["bits"] == 32 and doc["tile_rows"] == 0
                    and doc["with_numpy"] is True and (doc["python"], doc["numpy"]) == ("3.12.3", "2.5.1"),
                    f"{trial} changed conditions")
            sources = doc["sources"]
            binary = sources[_EXTENSION], sources[_MATH]
            helpers.setdefault(role, {k: sources[k] for k in helpers["final"]})
            require(sources == {**common, **helpers[role], _EXTENSION: binary[0], _MATH: binary[1]}
                    and all(re.fullmatch("[a-f0-9]{64}", h) for h in sources.values())
                    and builds.setdefault((role, build), binary) == binary, f"{trial} wrong build")
            for mode, memory in doc["memory"].items():
                fields = {"output_pool_bytes", "scratch_bytes"}
                if mode != "numpy":
                    fields.add("plan_peak_bytes")
                require(memory.keys() == fields and all(type(n) is int and n > 0 for n in memory.values()),
                        f"{trial} unexpected memory counters")
            summary = frames.verify(doc)
            require(summary.keys() == doc["bindings"].keys() == doc["memory"].keys(),
                    f"{trial} inconsistent mode metadata")
            for sample in doc["samples"]:
                require(all(type(sample[k]) is int and sample[k] >= 0
                            for k in (*frames.STAGES, "total_ns", "allocate_ns", "pwritev_ns",
                                      "seal_ns", "check_ns")), f"{trial} invalid stage duration")
                key = seed, height, sample["block"]
                pair = sample["input"], sample["result"]
                require(all(re.fullmatch("[0-9a-f]{64}", h) for h in pair)
                        and signatures.setdefault(key, pair) == pair, f"{trial} unmatched frame")
            if role == "base":
                base_ns = summary["snapshot"]["setup_and_all_ns"]
            for mode, stats in summary.items():
                binding = doc["bindings"][mode]
                require(set(binding) == {str(height)}, f"{trial} unexpected chunked computation")
                selected = binding[str(height)]
                allowed = {"numpy"} if mode == "numpy" else {"axon"}
                if mode != "numpy" and build == "dual":
                    allowed.update(("openblas", "onemkl"))
                require(selected["provider"] in allowed and selected["kernel"] and selected["reason"],
                        f"{trial} unexpected binding")
                total = stats["setup_and_all_ns"]
                rows.append(dict(
                    trial=trial, role=role, build=build, extension=binary[0], math=binary[1],
                    mode=mode, rows=height, warm_samples=blocks, samples=blocks+1,
                    seed=seed, profile=profile, binding=selected, producer_peak_kib=doc["producer_peak_kib"],
                    p50_ns=stats["total_ns"], compute_p50_ns=stats["compute_ns"],
                    total_vs_base_full=total/base_ns,
                    total_vs_full=total/summary["snapshot"]["setup_and_all_ns"],
                    total_vs_numpy=total/summary["numpy"]["setup_and_all_ns"],
                    **stats,
                ))
    require(helpers["base"] != helpers["final"], "reused runtime helpers")
    require(all(len({b[i] for b in builds.values()}) == 4 for i in (0, 1)), "reused frame binaries")
    return rows
