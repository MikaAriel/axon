#!/usr/bin/env python3
"""Repeat prepared Python real FFTs against NumPy and optionally native RFFT against FFTW.

One CPU, four fresh processes per build and alternating build order. No FFTW
linkage in AXON. Evidence verification and opt-in regression gates are offline.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .benchmark_python_fft import validate_fft, fingerprint, require
    from . import benchmark_signal as signal
else:
    from benchmark_python_fft import validate_fft, fingerprint, require
    import benchmark_signal as signal

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "tools/benchmark_python_fft.py"
NATIVE = ROOT / "benchmarks/performance-20261227/fft/rfft.cpp"
SCHEMA = "axon.fft-competition.v1"
LENGTHS = (64, 256, 1024, 4096, 16384)
NATIVE_LENGTHS = (256, 1024, 4096)
SEEDS = (1051, 5171, 8123, 28151)
ROUNDS, ITERATIONS, PAIRS = 10, 100, 20
FIELDS = ("cpu", "n", "run", "pair", "first", "kernel", "version", "calls",
          "axon_setup", "fftw_setup", "axon_ns", "fftw_ns", "axon_error", "fftw_error")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def library(build):
    extension, = build.glob("axon.*.so")
    return dict(math=digest(build/"libaxon_math.so"), extension=digest(extension))


def environment(build, lib=None):
    links = [str(build)]
    if lib:
        links.append(str(lib))
    if os.environ.get("LD_LIBRARY_PATH"):
        links.append(os.environ["LD_LIBRARY_PATH"])
    return dict(os.environ, PYTHONPATH=str(build), LD_LIBRARY_PATH=os.pathsep.join(links),
                PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def native_binary(build, prefix, exe):
    # Only the independent diagnostic executable includes fftw3.h.
    shared = [p for d in ("lib", "lib64") for p in (prefix/d).glob("**/libfftw3f.so")]
    require(len(shared) == 1, "expected one libfftw3f.so under PREFIX/lib or PREFIX/lib64")
    lib = shared[0].parent
    compiler = os.environ.get("CXX", "c++")
    subprocess.run([compiler, "-std=c++20", "-O3", "-DNDEBUG", "-I"+str(ROOT/"include"),
                    "-I"+str(prefix/"include"), str(NATIVE), "-L"+str(build), "-L"+str(lib),
                    "-laxon_math", "-lfftw3f", "-o", str(exe)], check=True)
    env = environment(build, lib)
    linked = subprocess.check_output(["ldd", str(exe)], env=env, text=True)
    for obj in (build/"libaxon_math.so", shared[0]):
        mapped, = [line.split("=>", 1)[1].split(" (", 1)[0].strip() for line in linked.splitlines()
                   if line.strip().startswith(obj.name) and "=>" in line]
        require(Path(mapped).samefile(obj), "wrong native library")
    return env, dict(fftw=digest(shared[0]), runner=digest(exe), source=digest(NATIVE))


def collect(build, baseline, prefix, cpu, frames=False):
    builds = {"candidate": build.resolve(strict=True)}
    if baseline:
        builds["baseline"] = baseline.resolve(strict=True)
    require(cpu in os.sched_getaffinity(0), "CPU outside allowed mask")
    original = os.sched_getaffinity(0)
    results = {name: dict(binary=library(path), python=[]) for name,path in builds.items()}
    try:
        os.sched_setaffinity(0, {cpu})
        with TemporaryDirectory() as folder:
            runners = {}
            if prefix:
                for name, path in builds.items():
                    exe = Path(folder)/name
                    env, meta = native_binary(path, prefix.resolve(strict=True), exe)
                    runners[name] = (exe, env)
                    results[name]["native"] = dict(binary=meta, samples=[])
            for index, seed in enumerate(SEEDS):
                for name in (reversed(builds) if index % 2 else builds):
                    path = builds[name]
                    report = subprocess.check_output([
                        sys.executable, "-B", str(PYTHON), "--json", "--cpu", str(cpu),
                        "--ops", "rfft", "irfft", "--seed", str(seed), "--lengths", *map(str, LENGTHS),
                        "--rounds", str(ROUNDS), "--iterations", str(ITERATIONS)], env=environment(path))
                    results[name]["python"].append(json.loads(report))
                    if frames:
                        stream = results[name].setdefault("frames", [])
                        for bits in (32,64):
                            output = subprocess.check_output([
                                sys.executable, "-B", str(ROOT/"tools/benchmark_signal.py"),
                                "--size", "1024", "--precision", str(bits), "--rounds", str(ROUNDS),
                                "--samples", str(ITERATIONS), "--seed", str(seed)], env=environment(path))
                            stream.append(json.loads(output))
                    if name in runners:
                        exe, env = runners[name]
                        for n in NATIVE_LENGTHS:
                            raw = subprocess.check_output([str(exe), str(n), str(index)], env=env, text=True)
                            results[name]["native"]["samples"].extend(csv.reader(io.StringIO(raw)))
        require(all(results[name]["binary"] == library(path) for name,path in builds.items()),
                "build changed during capture")
    finally:
        os.sched_setaffinity(0, original)
    doc = dict(schema=SCHEMA, cpu=cpu, builds=results, python_source=digest(PYTHON),
               fftw=bool(prefix), frames=frames, runner=digest(Path(__file__)))
    doc["fingerprint"] = fingerprint(doc)
    return doc


def native_samples(native, cpu):
    binary = native["binary"]
    require(all(valid_hash(binary[k]) for k in ("fftw", "runner", "source")), "missing native hash")
    rows = native["samples"]
    require(len(rows) == len(SEEDS)*len(NATIVE_LENGTHS)*PAIRS, "incomplete FFTW coverage")
    groups, versions, kernels = {}, set(), set()
    for i, values in enumerate(rows):
        r = dict(zip(FIELDS, values, strict=True))
        run, offset = divmod(i, len(NATIVE_LENGTHS)*PAIRS)
        j, pair = divmod(offset, PAIRS)
        n = NATIVE_LENGTHS[j]
        calls = 262144//n
        require([int(r[k]) for k in ("cpu", "n", "run", "pair", "calls")] == [cpu,n,run,pair,calls]
                and r["first"] == ("axon", "fftw")[(run+pair)%2], "missing or reordered native pair")
        versions.add(r["version"])
        kernels.add(r["kernel"])
        require(r["version"].startswith("fftw-") and r["kernel"] in ("baseline", "avx2", "neon"),
                "wrong native path")
        key = ("native", "rfft", 32, n)
        g = groups.setdefault(key, dict(axon=[], competitor=[], setup=[], competitor_setup=[]))
        for lib, target in (("axon","axon"), ("fftw","competitor")):
            elapsed, setup = int(r[lib+"_ns"]), int(r[lib+"_setup"])
            require(elapsed > 0 and setup > 0 and
                    0 <= float(r[lib+"_error"]) <= 24 * 2**-23 * math.sqrt(n), "invalid DFT or timing")
            data = g["setup" if lib == "axon" else "competitor_setup"]
            if not pair:
                data.append(setup)
            require(data[-1] == setup, "setup changed in one run")
            g[target].append(elapsed/calls)
    require(len(versions) == len(kernels) == 1, "mixed FFTW or AXON binaries")
    return groups


def validate(doc):
    require(doc["schema"] == SCHEMA and doc["fingerprint"] == fingerprint(doc), "invalid FFT record")
    builds, cpu = doc["builds"], doc["cpu"]
    require(set(builds) in ({"candidate"}, {"baseline","candidate"}) and type(cpu) is int and cpu >= 0,
            "invalid builds or affinity")
    require(type(doc["fftw"]) is bool and valid_hash(doc["runner"]) and valid_hash(doc["python_source"]),
            "invalid provenance")
    require(type(doc["frames"]) is bool, "invalid signal protocol")
    grouped, contexts, native_ids, frame_sources = {}, set(), set(), set()
    for name, data in builds.items():
        require(all(valid_hash(data["binary"][k]) for k in ("math", "extension")), "missing binary hash")
        require(doc["fftw"] == ("native" in data), "incomplete native suite")
        groups = grouped[name] = {}
        if doc["fftw"]:
            groups.update(native_samples(data["native"], cpu))
            native_ids.add(tuple(data["native"]["binary"][k] for k in ("source", "fftw")))
        math_ids = set()
        for seed, report in zip(SEEDS, data["python"], strict=True):
            validate_fft(report)
            env = report["conditions"]
            require(report["rounds"] == ROUNDS and report["iterations"] == ITERATIONS and
                    report["lengths"] == list(LENGTHS) and report["precisions"] == [32,64] and
                    report["ops"] == ["rfft","irfft"] and report["seed"] == seed and not report["quick"]
                    and report["requested_provider"] == "axon" and report["allowed_cpus"] == [cpu] and
                    env["allowed_cpus"] == [cpu] and env["extension_sha256"] == data["binary"]["extension"] and
                    report["math_build_id"] == env["math_build_id"] and
                    report["benchmark_sha256"] == doc["python_source"], "Python inputs or binary mismatch")
            contexts.add((report["boot_token"], report["python"], report["numpy"], env["hardware_key"]))
            math_ids.add(report["math_build_id"])
            for row in report["results"]:
                require(row["numpy_out"], "requires NumPy with reusable FFT output")
                key = ("python", row["op"], row["precision"], row["n"])
                g = groups.setdefault(key, dict(axon=[], competitor=[], setup=[], competitor_setup=[]))
                g["axon"].append(row["median_ns"]["prepared"])
                g["competitor"].append(row["median_ns"]["numpy"])
                g["setup"].append(row["prepare_ns"])
        require(len(math_ids) == 1, "mixed Python math builds")
        require(doc["frames"] == ("frames" in data), "incomplete signal comparison")
        if doc["frames"]:
            require(len(data["frames"]) == 2*len(SEEDS), "incomplete signal records")
            for i, frame in enumerate(data["frames"]):
                signal.validate(frame)
                env = data["python"][i//2]["conditions"]
                require(frame["math_build"] == env["math_build_id"] and
                        frame["runtime_build"] == env["runtime_build_id"] and
                        frame["numpy"] == env["numpy"] and frame["cpus"] == [cpu] and
                        frame["rounds"] == ROUNDS and frame["samples"] == ITERATIONS and
                        frame["size"] == 1024 and frame["seed"] == SEEDS[i//2] and
                        frame["precision"] == (32,64)[i%2] and valid_hash(frame["benchmark_sha256"]),
                        "inconsistent signal frame")
                frame_sources.add(frame["benchmark_sha256"])
                for method in ("separate", "graph"):
                    for stat in ("p50","p99"):
                        key = ("frame_"+stat, method, frame["precision"], 1024)
                        g = groups.setdefault(key, dict(axon=[], competitor=[], setup=[], competitor_setup=[]))
                        g["axon"].append(frame["summary_ns"][method][stat])
                        g["competitor"].append(frame["summary_ns"]["numpy"][stat])
                        g["setup"].append(frame["setup_ns"][method])
    require(len(frame_sources) <= 1, "mixed signal runners")
    require(len(contexts) == 1 and len(native_ids) <= 1, "different environment between comparisons")
    return grouped


def summarize(doc):
    groups = validate(doc)
    rows = []
    for key in sorted(groups["candidate"]):
        api, op, bits, n = key
        candidate = groups["candidate"][key]
        others = {"fftw" if api == "native" else "numpy":
                  (candidate["competitor"], candidate["competitor_setup"])}
        if "baseline" in groups:
            old = groups["baseline"][key]
            others["baseline"] = (old["axon"], old["setup"])
        for name, (reference, preparation) in others.items():
            pairs = list(zip(candidate["axon"], reference, strict=True))
            ratio = median(a/b for a,b in pairs)
            rows.append(dict(api=api, op=op, bits=bits, n=n, comparison=name, pairs=len(pairs),
                             wins=sum(a < b for a,b in pairs), axon_ns=median(candidate["axon"]),
                             other_ns=median(reference), axon_setup_ns=median(candidate["setup"]),
                             other_setup_ns=median(preparation) if preparation else None,
                             paired_axon_over_other=ratio))
    return rows


def gate(rows, required):
    for name in required:
        selected = [r for r in rows if r["comparison"] == name]
        require(selected, f"requested comparison missing: {name}")
        failures = [f'{r["api"]}/{r["op"]}/{r["bits"]}/{r["n"]}' for r in selected
                    if r["paired_axon_over_other"] >= 1 or 2*r["wins"] <= r["pairs"]]
        require(not failures, f"{name} median or win gate failed: {', '.join(failures)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--measure", type=Path, help="new .json or .json.gz capture")
    mode.add_argument("--verify", type=Path, help="reproduce a table offline")
    p.add_argument("--build", type=Path)
    p.add_argument("--cpu", type=int)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--fftw-prefix", type=Path)
    p.add_argument("--signal", action="store_true", help="also measure three-channel 1024-point frames")
    p.add_argument("--require-faster-than", nargs="+", choices=("numpy", "fftw", "baseline"), default=[])
    args = p.parse_args()
    if args.measure:
        if args.cpu is None or not args.build:
            p.error("--measure requires --build and --cpu")
        doc = collect(args.build, args.baseline, args.fftw_prefix, args.cpu, args.signal)
    else:
        if args.build or args.baseline or args.fftw_prefix or args.signal or args.cpu is not None:
            p.error("--verify reads only the supplied capture")
        raw = args.verify.read_bytes()
        doc = json.loads(gzip.decompress(raw) if args.verify.suffix == ".gz" else raw)
    rows = summarize(doc)
    if args.measure:
        raw = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
        with args.measure.open("xb") as stream:
            stream.write(gzip.compress(raw, mtime=0) if args.measure.suffix == ".gz" else raw)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    gate(rows, args.require_faster_than)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"benchmark_fft_competition: {exc}")
