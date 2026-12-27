"""Read public AXON profiles without installing optional libraries or changing caches."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import profile_catalog as index


class ProfileCatalogTest(unittest.TestCase):
    def test_checked_in_records_and_cli(self):
        rows = index.catalog()
        self.assertGreaterEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(set(row), {"hardware", "runtime", "numeric", "python", "rt", "evidence"})
            proof = row["evidence"]
            source = index.ROOT / proof["path"]
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), proof["sha256"])
            self.assertEqual(proof["target"], source.parent.name)
        cli = [sys.executable, "-B", str(ROOT / "tools/profile_catalog.py")]
        # Device and RT profiles are independent of NumPy and the optional Python runtime.
        result = subprocess.check_output(cli + ["--kind", "device", "--target", "raspberry-pi-zero-w",
                                                "--json"], text=True)
        old = next(d for d in json.loads(result) if d["evidence"]["status"] == "historical")
        self.assertEqual(old["hardware"]["machine"], "armv6l")
        self.assertEqual(old["runtime"]["requests"], 60480)
        self.assertIn("prior_build", old["evidence"]["limitations"])
        self.assertIsNone(old["rt"])
        self.assertIsNone(old["python"])
        self.assertIsNone(old["numeric"]["math_build_id"])
        self.assertEqual(index.catalog(target="does-not-exist"), [])
        with self.assertRaises(ValueError):
            index.catalog(target="../private")

    def test_rt_profiles_remain_separate(self):
        target = "xeon-e5-2696-v4-kvm-debian13-rt"
        records = index.catalog(kind="rt", target=target)
        self.assertGreaterEqual(len(records), 3)
        sample = next(r for r in records if r["evidence"]["path"].endswith("20261227T040410Z.json"))
        self.assertEqual(sample["rt"]["scheduled"], 200000)
        self.assertEqual(sample["rt"]["deadline_misses"], 0)
        self.assertEqual(sample["rt"]["host_placement"], "unverified")
        self.assertIn("gemm", sample["numeric"]["workload"])
        self.assertEqual(sample["numeric"]["kernels"], ["avx2_fma"])
        self.assertIsNone(sample["python"])

    def test_bad_sources_fail_closed(self):
        for kind, field in (("device", "summary"), ("rt", "blocks")):
            row = index.catalog(kind=kind)[0]
            path = Path(row["evidence"]["path"])
            src = json.loads((index.ROOT / path).read_text())
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / path
                dest.parent.mkdir(parents=True)
                dest.write_text(json.dumps(dict(src, target="other")))
                with self.assertRaisesRegex(ValueError, "target differs"):
                    index.catalog(tmp)
                src[field] = []
                dest.write_text(json.dumps(src))
                with self.assertRaises(ValueError):
                    index.catalog(tmp)

    def test_incomplete_device(self):
        device = index.device_profile
        settings = dict(side=16, precision=32, modes=["direct"], depths=[1], queues=[1],
                        rounds=1, batches=1, seed=1, trace=False)
        doc = dict(schema=device.SCHEMA, status="incomplete", target="example",
                   hardware=dict(schema="axon.inspect.v1", math_build="sample"),
                   benchmark_sha256="a"*64, boot=None, settings=settings, aggregate=[],
                   runs=[dict(round=1, mode="direct", depth=1, queue=0, failure="ValueError")])
        doc["digest"] = device.digest(device.canonical(doc))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "devices/example/20261227T120000Z.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(doc))
            (row,) = index.catalog(tmp)
            self.assertEqual(row["evidence"]["status"], "incomplete")
            self.assertEqual(row["runtime"]["requests"], 0)
            self.assertEqual(row["numeric"]["kernels"], [])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_python_delegation_and_location(self):
        # Only the delegation contract is exercised here. The real validator
        # owns the format and checks of every nested benchmark.
        checker = Mock()
        doc = dict(schema="axon.python-profile.v1", target="example", boot_token=None,
                   created_utc="20261227T120000Z", quick=True,
                   conditions=dict(python_minor="3.12", arch="x86_64"),
                   measurements={"python-f32": {"precision": 32}, "python-fft": {"ops": ["rfft"]}})
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"python_profile": checker}):
            path = Path(tmp) / "python/example/20261227T120000Z.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(doc))
            self.assertEqual(index.catalog(tmp, kind="rt"), [])
            checker.check.assert_not_called()
            (row,) = index.catalog(tmp)
            checker.check.assert_called_once_with(doc)
            self.assertEqual(row["python"]["python_minor"], "3.12")
            self.assertEqual(row["numeric"]["fft"]["ops"], ["rfft"])
            self.assertIs(row["evidence"]["quick"], True)
            self.assertIsNone(row["rt"])
            checker.check.side_effect = ValueError("invalid measurement")
            with self.assertRaisesRegex(ValueError, "invalid measurement"):
                index.catalog(tmp)
            checker.check.side_effect = None
            path.rename(path.with_name("20261227T120001Z.json"))
            with self.assertRaisesRegex(ValueError, "timestamp"):
                index.catalog(tmp)


if __name__ == "__main__":
    unittest.main()
