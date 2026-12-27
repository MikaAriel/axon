"""End-to-end collector checks and independent-boot rule verification."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import device_profile as device

BUILD = Path(sys.argv.pop(1))


def seal(doc):
    doc.pop("digest", None)
    doc["digest"] = device.digest(device.canonical(doc))
    return doc


def args(**kwargs):
    opts = dict(build=BUILD, target="fixture", side=16, precision=32, modes=list(device.MODES),
                depths=[1, 4], queues=[1, 4], batches=4, rounds=1, seed=13, trace=True)
    return argparse.Namespace(**(opts | kwargs))


def reference(path):
    # Synthetic timing evidence exercises the gate only, never the catalogue.
    folder = path / "fixture"
    folder.mkdir()
    settings = dict(side=16, precision=32, modes=["fixed"], depths=[1, 4], queues=[1, 4],
                    batches=100, rounds=5, seed=13, trace=False)
    build = "a"*64 + "-Release"
    env = dict(hardware_key="a"*16, runtime_build=build, math_build=build)
    rule = dict(profile="throughput", side=16, precision=32, depth=4, queue=4,
                max_p99_ns=300, max_managed_bytes=65536, evidence=[])
    runs, aggregate = [], {}
    for i, mode, d, q in device.schedule(settings):
        row = dict.fromkeys(device.METRICS, 0)
        row.update(round=i, mode=mode, depth=d, queue=q, requests=d*100, frame_payload_bytes=d*1024,
                   request_slots=d+1, peak_managed_bytes=16384, over_1ms=0,
                   kernel="baseline", source_sha256="c"*64,
                   elapsed_ns=d*10000 if d == 1 else d*7500,
                   timing={"observed_ns": device.distribution([100])})
        runs.append(row)
        aggregate[d, q] = dict(mode=mode, depth=d, queue=q, requests=d*500,
                                observed_ns=row["timing"]["observed_ns"])
    for boot in range(3):
        key = f"2000010{boot+1}T000000Z"
        rule["evidence"].append(key)
        doc = dict(schema=device.SCHEMA, target="fixture", status="complete", settings=settings,
                   hardware=dict(env, schema="axon.inspect.v1", allowed_cpus=[0]), runs=runs,
                   aggregate=list(aggregate.values()), kernel="test", boot=str(boot)*64, benchmark_sha256="b"*64)
        device.store(folder / (key+".json"), seal(doc))
    file = path / "fixture.json"
    device.store(file, dict(env, schema=device.RULES, target="fixture", rules=[rule]))
    return file


class DeviceTests(unittest.TestCase):
    def test_raw_record(self):
        for trace in (False, True):
            doc = device.collect(args(modes=["fixed", "direct", "worker"], depths=[1],
                                      queues=[1], rounds=2, raw=True, trace=trace))
            self.assertEqual(device.check(doc), 24)
            for mutate in ("missing", "changed", "summary", "aggregate"):
                other = copy.deepcopy(doc)
                row = other["runs"][0]
                if mutate == "missing":
                    del row["raw"]
                elif mutate == "changed":
                    row["raw"]["observed_ns"][0] += 1
                elif mutate == "summary":
                    row["over_1ms"] = (row["over_1ms"] + 1) % 5
                else:
                    other["aggregate"][0]["observed_ns"]["p50"] += 1
                with self.assertRaises(ValueError):
                    device.check(seal(other))
        with self.assertRaisesRegex(ValueError, "too many raw"):
            device.collect(args(rounds=100, batches=10000, raw=True))

    def test_periodic_samples(self):
        # Two skipped periods followed by a late result, then a successful
        # completion, a rejected submission and a final fully missed wait.
        summary = dict(iterations=7, dispatch="inline", guard_us=0, period_ns=1000,
                       skipped_releases=4, expired_before_submission=1, expired_before_dispatch=0,
                       completed_late=1, on_time_verified=1, verified=2, accepted_slots=0,
                       returned_slots=0, deadline_misses=6, max_consecutive_misses=3)
        raw = dict(outcomes="SSLORSS", resume_delay_ns=[2000, 1, 950, 3500],
                   release_delay_ns=[2010, 1, 955, 3550], queue_ns=[],
                   service_ns=[905, 20], scheduled_to_completion_ns=[1000, 25])
        summary["samples"] = raw
        for key, values in raw.items():
            if key != "outcomes":
                summary[key] = (dict(count=len(values), p50=sorted(values)[(len(values)-1)//2],
                                     p99=max(values), p999=max(values), max=max(values))
                                if values else None)
        self.assertEqual(device.check_periodic(summary)["deadline_misses"], 6)
        for mutation in (dict(max_consecutive_misses=2), dict(deadline_misses=5),
                         dict(samples={**raw, "outcomes": "SSOLRSS"}),
                         dict(samples={**raw, "outcomes": "LSSORSS"}),
                         dict(samples={**raw, "release_delay_ns": []})):
            with self.assertRaises(ValueError):
                device.check_periodic({**summary, **mutation})

    def test_trace(self):
        doc = device.collect(args())
        self.assertEqual(doc["status"], "complete")
        self.assertEqual(device.check(doc), (1 + 6*(1+1+4))*4)
        incomplete = copy.deepcopy(doc)
        del incomplete["runs"][0]["timing"]["verify_ns"]
        with self.assertRaises(ValueError):
            device.check(seal(incomplete))
        doc["runs"][0]["elapsed_ns"] += 1
        with self.assertRaises(ValueError):
            device.check(doc)
        doc["runs"].pop()
        with self.assertRaises(ValueError):
            device.check(seal(doc))

    def test_trace_off(self):
        doc = device.collect(args(trace=False, modes=["fixed"], precision=64, side=32))
        self.assertEqual(device.check(doc), 24)
        self.assertNotIn("callback_ns", doc["runs"][0]["timing"])

    def test_limits(self):
        cmd = [BUILD/"axon_profile", "--json", "--recommend", "--endpoint", "local",
               "--numeric", "matmul,f32,axon,16,16,16"]
        doc = json.loads(subprocess.check_output(cmd + ["--pool-policy", "required", "--simultaneous", "4"]))
        self.assertEqual(doc["request_slots"], 5)
        self.assertTrue(doc["recommendation"]["worker_storage_deferred"])
        self.assertEqual(doc["recommendation"]["frame_payload_bytes"], 4096)
        self.assertIn("hardware", doc["timings_ns"])
        self.assertEqual(doc["numeric"][0]["provider"], "axon")
        for extra in (["--simultaneous", "4294967297"], ["--pool-policy", "required", "--memory-budget", "0"],
                      ["--pool-policy", "required", "--managed-budget-bytes", "1"]):
            self.assertNotEqual(subprocess.run(cmd + extra, capture_output=True).returncode, 0)

    def test_incomplete(self):
        doc = device.collect(args(modes=["direct"], trace=False))
        doc["runs"][0]["failure"] = "invalid"
        doc["aggregate"] = []
        with self.assertRaises(ValueError):
            device.check(seal(doc))
        doc["status"] = "incomplete"
        self.assertEqual(device.check(seal(doc)), 0)

    def test_rules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = reference(root)
            device.verify_rules(file, root)
            table = json.loads(file.read_text())
            for mutation in ({"max_p99_ns": 1}, {"max_managed_bytes": 1024},
                             {"evidence": ["20000101T000000Z"] * 3}, {"side": 64}, {"depth": 8}):
                invalid = copy.deepcopy(table)
                invalid["rules"][0].update(mutation)
                file.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    device.verify_rules(file, root)

    def test_recognition_requires_matching_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = reference(root)
            path = root / "fixture/20000101T000000Z.json"
            doc = json.loads(path.read_text())
            for field in ("boot", "benchmark_sha256"):
                bad = dict(doc, **{field: "missing"})
                with self.assertRaises(ValueError):
                    device.check(seal(bad))
            doc["runs"][0]["kernel"] = "different"
            path.write_text(json.dumps(seal(doc)))
            with self.assertRaisesRegex(ValueError, "kernel changed"):
                device.verify_rules(file, root)


if __name__ == "__main__":
    unittest.main()
