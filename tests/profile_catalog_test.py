"""Read public AXON profiles without installing optional libraries or changing caches."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import profile_catalog as index
import benchmark_archive as archive


class ArchiveTest(unittest.TestCase):
    def test_reproducible_snapshot_and_source_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            names = ["benchmarks/A.json", "benchmarks/B.csv"]
            (root / "benchmarks").mkdir()
            for name in names:
                (root / name).write_text(name)
            a, b = root / "a.zip", root / "b.zip"
            archive.pack(a, root, names)
            archive.pack(b, root, names)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(archive.verify(a, root, names), 2)
            (root / names[0]).write_text("change")
            with self.assertRaisesRegex(ValueError, "source changed"):
                archive.verify(a, root, names)
            self.assertEqual(archive.verify(a), 2)
            with self.assertRaises(FileExistsError):
                archive.pack(a, root, names)
            with self.assertRaises(ValueError):
                archive.verify(a, root, names[1:])

    def test_reject_invalid_paths_and_manifest(self):
        for name in ("benchmarks/../README.md", "profiles/test", "/benchmarks/test", "benchmarks/a\\b"):
            with self.assertRaises(ValueError):
                archive.validate_names([name])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "test.zip"
            with zipfile.ZipFile(dest, "w") as z:
                z.writestr(archive.info("benchmarks/test"), b"new")
                z.writestr(archive.info(archive.MANIFEST), archive.manifest({}))
            with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                archive.verify(dest)


class ProfileCatalogTest(unittest.TestCase):
    def test_published_markdown_lists_every_source_once(self):
        records = index.catalog()
        text = (index.ROOT / "PROFILES.md").read_text(encoding="utf-8")
        self.assertEqual(text, index.markdown_index(records))
        self.assertNotIn(str(index.ROOT), text)
        for record in records:
            proof = record["evidence"]
            self.assertEqual(text.count(f"[{proof['target']}]({proof['path']})"), 1)
        self.assertIn("| historical | Unrecorded |", text)
        self.assertEqual(index.recorded_time("20261227T071856Z"), "2026-12-27 07:18:56")
        self.assertEqual(index.recorded_time("2026-12-27T16:18:56+09:00"), "2026-12-27 07:18:56")

    def test_markdown_cli_drift_and_incompatible_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = [sys.executable, "-B", str(ROOT / "tools/profile_catalog.py"), tmp]
            path = root / "PROFILES.md"
            source = Path(index.catalog(kind="device")[0]["evidence"]["path"])
            (root / source).parent.mkdir(parents=True)
            (root / source).write_bytes((index.ROOT / source).read_bytes())

            def reject(*args):
                result = subprocess.run(cli + list(args), capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("error:", result.stderr)

            reject("--check-index")
            self.assertFalse(path.exists())
            subprocess.check_output(cli + ["--write-index"])
            subprocess.check_output(cli + ["--check-index"])
            original = path.read_bytes()
            path.write_bytes(b"stale")
            reject("--check-index")
            for mode in ("--check-index", "--write-index"):
                reject(mode, "--target", "raspberry-pi-zero-w")
                reject(mode, "--kind", "device")
                reject(mode, "--json")
            reject("--write-index", "--check-index")
            self.assertEqual(path.read_bytes(), b"stale")
            path.write_bytes(original)
            # A valid record can change without changing its target, status or date.
            with (root / source).open("ab") as stream:
                stream.write(b"\n")
            reject("--check-index")
            self.assertEqual(path.read_bytes(), original)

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

    def test_panel_records_are_local_and_bound_to_their_raw_data(self):
        rows = index.catalog(kind="panel")
        self.assertTrue(rows)
        for row in rows:
            source = row["evidence"]
            self.assertEqual(source["scope"], "local")
            self.assertIn(row["numeric"]["winner"], row["numeric"]["candidates"])
            self.assertTrue(source["boot_token"])
            self.assertGreaterEqual(row["runtime"]["calls"], 20)
        original = Path(rows[0]["evidence"]["path"])
        raw = (index.ROOT / original).read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / original
            dest.parent.mkdir(parents=True)
            dest.write_bytes(raw)
            self.assertEqual(index.catalog(tmp, kind="panel"), rows[:1])
            duplicate = dest.parent.parent / "other" / dest.name
            duplicate.parent.mkdir()
            duplicate.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "duplicate panel"):
                index.catalog(tmp)
            duplicate.unlink()
            changed = json.loads(raw)
            changed["key"]["calls"] += 1
            dest.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                index.catalog(tmp)
            dest.write_bytes(raw)
            dest.rename(dest.with_name("20261227-unrelated.json"))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                index.catalog(tmp)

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
