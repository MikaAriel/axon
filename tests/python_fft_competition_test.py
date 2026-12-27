"""Replay and regression checks for real FFT comparison captures, no FFTW required."""
from copy import deepcopy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import benchmark_fft_competition as bench


def synthetic_capture():
    binary = dict(math="a"*64, extension="b"*64)
    cpu = 5
    conditions = dict(arch="mock", math_build_id="test", numpy="test", allowed_cpus=[cpu],
                      extension_sha256=binary["extension"], layout="C", hardware_key="test",
                      runtime_build_id="mock-runtime")
    reports, samples = [], []
    for run, seed in enumerate(bench.SEEDS):
        report = dict(schema="axon.python-fft.v1", status="complete", verified=True, quick=False,
                      seed=seed, boot_token="3"*64, arch="mock", python="test", numpy="test",
                      allowed_cpus=[cpu], conditions=conditions, math_build_id="test",
                      benchmark_sha256="d"*64, blas_threads_requested=1, requested_provider="axon",
                      lengths=list(bench.LENGTHS), ops=["rfft", "irfft"], precisions=[32,64],
                      rounds=bench.ROUNDS, iterations=bench.ITERATIONS, results=[])
        times = dict(numpy=900, prepared=600)
        for op in report["ops"]:
            for bits in report["precisions"]:
                for n in bench.LENGTHS:
                    report["results"].append(dict(
                        op=op, precision=bits, n=n, kernel="mock", provider="axon",
                        numpy_out=True, prepare_ns=2000, reference_peak=1, max_abs_error=0,
                        samples_ns={k:[v*bench.ITERATIONS]*bench.ROUNDS for k,v in times.items()},
                        median_ns=times))
        report["fingerprint"] = bench.fingerprint(report)
        reports.append(report)
        for n in bench.NATIVE_LENGTHS:
            for pair in range(bench.PAIRS):
                samples.append(list(map(str, (cpu, n, run, pair, ("axon","fftw")[(run+pair)%2],
                                              "avx2", "fftw-test", 262144//n, 20, 50, 40, 70, 0, 0))))
    candidate = dict(binary=binary, python=reports, native=dict(
        binary=dict(fftw="e"*64, source="1"*64, runner="f"*64), samples=samples))
    doc = dict(schema=bench.SCHEMA, cpu=cpu, builds=dict(candidate=candidate), fftw=True, frames=False,
               runner="c"*64, python_source="d"*64)
    doc["fingerprint"] = bench.fingerprint(doc)
    return doc


class Competition(unittest.TestCase):
    def setUp(self):
        self.doc = synthetic_capture()
        self.candidate = self.doc["builds"]["candidate"]

    def invalid(self):
        self.doc["fingerprint"] = bench.fingerprint(self.doc)
        with self.assertRaises(ValueError):
            bench.summarize(self.doc)

    def test_missing_dependency_is_not_a_pass(self):
        rows = bench.summarize(self.doc)
        self.assertEqual(len(rows), 23)
        bench.gate(rows, ("fftw","numpy"))
        self.doc["fftw"] = False
        self.invalid()
        del self.candidate["native"]
        self.doc["fingerprint"] = bench.fingerprint(self.doc)
        rows = bench.summarize(self.doc)
        self.assertEqual(len(rows), 20)
        for key in ("fftw", "baseline"):
            with self.assertRaises(ValueError):
                bench.gate(rows, (key,))

    def test_native_metadata_error_order_and_coverage(self):
        data = self.candidate["native"]["samples"]
        for field, wrong in ((0,"7"), (1,"64"), (2,"9"), (3,"3"), (4,"fftw"), (6,"bad"),
                             (7,"41"), (8,"40"), (10,"0"), (12,"NaN"), (13,"5")):
            start = data[0][field]
            data[0][field] = wrong
            self.invalid()
            data[0][field] = start
        data.pop()
        self.invalid()

    def test_reused_seed_and_wrong_binary(self):
        report = self.candidate["python"][1]
        report["seed"] = bench.SEEDS[0]
        report["fingerprint"] = bench.fingerprint(report)
        self.invalid()
        report["seed"] = bench.SEEDS[1]
        report["fingerprint"] = bench.fingerprint(report)
        self.candidate["binary"]["extension"] = "c"*64
        self.invalid()

    def test_signal_order_freshness_and_pool(self):
        self.doc["frames"] = True
        frames = self.candidate["frames"] = []
        durations = {method: 1000 for method in bench.signal.PATHS}
        for seed in bench.SEEDS:
            for bits in (32,64):
                frame = dict(schema=bench.signal.SCHEMA, precision=bits, math_build="test",
                             runtime_build="mock-runtime", numpy="test", cpus=[5], size=1024,
                             seed=seed, benchmark_sha256="b"*64, samples=bench.ITERATIONS,
                             rounds=bench.ROUNDS, pool_growths=0, pool_blocks=4, pool_setup_ns=100,
                             input_bytes=3*1024*(bits//8), setup_ns=durations,
                             first_frame_ns=durations, runs=[])
                for r, method in bench.signal.schedule(bench.ROUNDS, seed):
                    frame["runs"].append(dict(round=r, path=method, ns=[100]*bench.ITERATIONS,
                                              peaks=list(bench.signal.TONES)*(bench.ITERATIONS//4),
                                              max_abs_error=0, max_relative_l2=0))
                frame["summary_ns"] = bench.signal.summary(frame)
                frame["digest"] = bench.signal.digest(frame)
                frames.append(frame)
        self.doc["fingerprint"] = bench.fingerprint(self.doc)
        rows = bench.summarize(self.doc)
        self.assertEqual(len(rows), 31)
        self.assertEqual(sum(row["comparison"] == "fftw" for row in rows), 3)
        self.assertEqual(sum(row["comparison"] == "numpy" for row in rows), 28)
        for field, wrong in (("cpus", [6]), ("pool_growths", 1), ("runtime_build", "other")):
            old = frames[0][field]
            frames[0][field] = wrong
            frames[0]["digest"] = bench.signal.digest(frames[0])
            self.invalid()
            frames[0][field] = old
        frames.pop()
        self.invalid()

    def test_regression_replay(self):
        old = self.doc["builds"]["baseline"] = deepcopy(self.candidate)
        self.doc["fingerprint"] = bench.fingerprint(self.doc)
        with self.assertRaises(ValueError):
            bench.gate(bench.summarize(self.doc), ("baseline",))
        old["native"]["binary"]["fftw"] = "0"*64
        self.invalid()

    def test_reject_edited_summary_or_bad_output(self):
        self.doc["cpu"] = 3
        with self.assertRaises(ValueError):
            bench.summarize(self.doc)
        self.doc["cpu"] = 5
        report = self.candidate["python"][0]
        report["results"][0]["max_abs_error"] = 10
        report["fingerprint"] = bench.fingerprint(report)
        self.invalid()


if __name__ == "__main__":
    unittest.main()
