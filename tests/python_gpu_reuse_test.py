"""Offline decision and release tests. All simulated evidence stays in temporary directories."""
import gzip
import json
import random
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_gpu_reuse as reuse
import authorize_gpu_policy as admit
from benchmark_gpu_policy import policy


class ReuseTests(unittest.TestCase):
    key = ("transpose", 32, 128, 128, 128, 1000)

    def test_distinct_ops_and_exact_call_count(self):
        other = ("masked_pool", 32, 8, 512, 32, 1000)
        rules = {self.key: -1, ("transpose", 64, 64, 64, 64, 1000): -1,
                 self.key[:-1] + (10,): -1, other: 32}
        self.assertEqual(reuse.choose(rules, reuse.DEFAULT_OPS, 2), [self.key, other])
        self.assertEqual(reuse.choose(rules, ["masked_pool"], 1), [other])

    def test_crossing_is_strict_and_bounded(self):
        self.assertEqual(reuse.crossing([1, 10], [4, 1], 0), 4)
        self.assertEqual(reuse.crossing([10, 1], [4, 1], 0), 1)
        self.assertIsNone(reuse.crossing([1, 10], [4, 4], 0))
        self.assertIsNone(reuse.crossing([1, 10], [4, 1], 3000))

    def fixture(self):
        raw = {}
        for n in (1, 4, 6, 10, 100, 1000):
            first = reuse.schedule(15, self.key, n, 6)
            self.assertEqual(sum(first), 3)
            raw[str(n)] = [dict(first=i, times=[[1, 1+4*n, [4]*n], [10, 10+n, [1]*n]]) for i in first]
        results = reuse.analyze(raw, self.key, 15, 6, 6)
        case = dict(key=self.key, raw=raw, flags=2, decision=-1, kernel="transpose_tiled", **results)
        return dict(schema=reuse.SCHEMA, profile="a"*64, scope="local", seed=15, pairs=6, load_ns=6,
                    cases=[case])

    def test_measured_counts_only(self):
        doc = json.loads(json.dumps(reuse.policy.seal(self.fixture())))
        case = doc["cases"][0]
        self.assertEqual(reuse.verify(doc), dict(cases=1, timed_calls=1121*12))
        self.assertEqual(case["predicted_first_faster"], dict(binding_only=4, with_one_load=6))
        self.assertEqual(case["recommended_exact_counts"], [1000])
        self.assertTrue(all(r["p99_ns"] is None and r["verdict"] == "diagnostic" for r in case["curve"][:-1]))

    def test_tampered_or_missing_measurements(self):
        for change in ("ratio", "missing", "first", "duration", "wrong_count"):
            doc = self.fixture()
            case = doc["cases"][0]
            row = case["raw"]["4"][0]
            if change == "ratio":
                case["curve"][1]["ratio"] = 10
            elif change == "missing":
                del case["raw"]["6"]
            elif change == "first":
                row["first"] ^= 1
            elif change == "duration":
                row["times"][1][1] = 5
            else:
                row["times"][0][2].pop()
            with self.assertRaises(ValueError):
                reuse.verify(reuse.policy.seal(doc))


class InstallationTests(unittest.TestCase):
    """Exercise the real offline reviewer against simulated GPU timings and process boundaries."""
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.directory = self.root / "active"
        self.gpu = dict.fromkeys(policy.FIELDS, 0)
        self.gpu.update(device_key="777", runtime="build", math="math", driver="a"*64)
        self.libs = dict(cublas=[12,6,4], cublaslt=120604)
        self.context = dict(host=policy.host_conditions(), identity=self.gpu, libraries=self.libs,
                            tools=admit.tools())
        self.fail_boot = self.fail_final = False
        for obj, k, v in ((admit, "launch", self.phase), (admit, "observe", lambda device:self.context),
                          (admit.bench, "collect", self.collect), (admit.bench, "confirm", self.confirm),
                          (admit.bench, "audit", self.audit), (admit.bench, "replay", self.replay),
                          (policy, "identity", lambda ctx:self.gpu), (policy, "libraries", lambda:self.libs)):
            mocked = patch.object(obj, k, v)
            mocked.start()
            self.addCleanup(mocked.stop)

    def phase(self, root, device, phase):
        with patch.object(admit, "PROCESS", admit.secrets.token_hex(32)):
            admit.execute_phase(root, device, phase)

    @staticmethod
    def trial(keys, seed, stream, fail=False):
        cases = []
        order = [0,1]*3
        random.Random(seed).shuffle(order)
        for index, key in enumerate(keys):
            key = list(key)
            case = dict(key=key, verified=True, flags=2, kernel="transpose_tiled",
                        algorithm=-1, pairs=[], order=order)
            for i, first in enumerate(order):
                pair = [None, None]
                for side in (first, 1-first):
                    duration = 100 if not side else (110 if fail and not index else 80)
                    times = [duration]*1000
                    total = 50 + sum(times)
                    pair[side] = admit.bench.summarize(50, total, times)
                    print(json.dumps([seed, key, i, side, 50, total, times]), file=stream)
                case["pairs"].append(pair)
            cases.append(case)
        return dict(seed=seed, cases=cases)

    def collect(self, args, *, keys, tune_seed, seeds):
        args.tune.touch()
        with gzip.open(args.raw, "xt") as stream:
            trials = [dict(**self.trial(keys, seed, stream), libraries=self.libs) for seed in seeds]
        return policy.seal(dict(schema=policy.SCHEMA, scope="local", identity=self.gpu,
                                runs=[dict(boot=self.context["boot"], trials=trials)]))

    def confirm(self, path, device, raw, *, seed):
        doc = admit.read(path)
        keys = policy.inspect(doc, explicit=True)
        with gzip.open(raw, "xt") as stream:
            trial = self.trial(keys, seed, stream)
        trial.update(mode="public_reload", source=doc["fingerprint"], libraries=self.libs)
        doc["runs"][0]["trials"].append(trial)
        return policy.seal(doc)

    def replay(self, path, device, source, *, seed):
        table, doc = admit.read(path), admit.read(source)
        winners = policy.unpack_policy(table, True)
        checks = []
        for case in doc["runs"][0]["trials"][0]["cases"]:
            key = case["key"]
            for n in (1000,999):
                reason = "gpu_profile" if n == 1000 and tuple(key) in winners else "resident_inputs"
                checks.append(dict(key=key, expected_calls=n, reason=reason))
        return dict(fingerprint=doc["fingerprint"], execution=table["fingerprint"],
                    seed=seed, selected=len(winners), checked=checks)

    def audit(self, path, source, device, raw, *, seed):
        table = admit.read(path)
        fail = self.fail_boot if table["scope"] == "local" else self.fail_final
        with gzip.open(raw, "xt") as stream:
            trial = self.trial(policy.unpack_policy(table, True), seed, stream, fail)
        return policy.seal(dict(schema="axon.cuda-audit.v1", execution=table["fingerprint"], **trial))

    def independent_boot(self, name, *, side=1024):
        path = self.root / name
        self.context["boot"] = policy.digest(name)
        admit.collect(path, 0, "transpose", 32, side)
        return path

    def test_install_replay_and_rollback(self):
        boots = [self.independent_boot(str(n)) for n in range(3)]
        with self.assertRaises(ValueError):
            admit.install(boots[0], self.directory)
        with self.assertRaises(ValueError):
            admit.review(self.root/"duplicate", boots[:2]+boots[:1], 0)
        review = self.root / "review"
        self.context["boot"] = "f"*64
        admit.review(review, boots, 0)
        installed = admit.install(review, self.directory)
        path = self.directory/"777.json"
        table = admit.read(review/"execution.json")
        expected = (policy.unpack_policy(table, False), "reviewed")
        self.assertEqual(policy.load(path, None, False), expected)
        with patch.object(policy, "host_conditions", return_value={}):
            self.assertEqual(policy.load(path, None, False), ({}, "host_mismatch"))
        with self.assertRaises(FileExistsError):
            admit.install(review, self.directory)
        version = installed["version"]
        other = self.root/"second"
        admit.review(other, boots, 0)
        updated = admit.install(other, self.directory, replace=True)
        self.assertEqual(updated["previous"], version)
        self.assertNotEqual(updated["version"], version)
        self.assertEqual(admit.rollback(self.directory, "777", version)["version"], version)
        self.assertEqual(policy.load(path, None, False), expected)
        damaged = admit.read(path)
        damaged["receipt"]["execution"] = "f"*64
        path.write_text(json.dumps(policy.seal(damaged)))
        self.assertEqual(policy.load(path, None, False), ({}, "invalid"))

    def test_audit_intersection_and_no_promotion_after_failure(self):
        first = self.independent_boot("a", side=None)
        second = self.independent_boot("b", side=None)
        self.fail_boot = True
        third = self.independent_boot("c", side=None)
        self.fail_final = True
        review = self.root / "review"
        report = admit.review(review, [first, second, third], 0)
        self.assertEqual((report["selected"], report["passed"]), (2,1))
        with self.assertRaises(ValueError):
            admit.install(review, self.directory)
        self.assertFalse(self.directory.exists())

    def test_evidence_changes_rejected(self):
        root = self.independent_boot("a")
        for name in ("replay.json", "audit.json", "screen.json", "manifest.json", "environment.json",
                     "confirm.json", "execution.json", "verified.json", "audit.receipt"):
            path = root/name
            saved = path.read_bytes()
            path.write_text("{}")
            with self.subTest(name=name), self.assertRaises((ValueError,KeyError)):
                admit.verify(root)
            path.write_bytes(saved)
        for name in ("audit.gz","screen.gz","confirm.gz"):
            with gzip.open(root/name, "at") as stream:
                print("extra", file=stream)
            with self.assertRaises(ValueError):
                admit.verify(root)
            # The following evidence should be checked against an unmodified prefix.
            root = self.independent_boot(name)

    def test_reused_process_seed_and_legacy_install_rejected(self):
        root = self.independent_boot("a")
        boot = admit.verify(root)
        with self.assertRaises(ValueError):
            admit.unique_provenance(boot["manifest"], [], [boot])
        with self.assertRaises(ValueError):
            admit.unique_provenance(boot["manifest"], ["a"*64, "a"*64], [])
        with self.assertRaisesRegex(ValueError, "authorize_gpu_policy"):
            admit.bench.install(None, None, None, None, None, self.directory)
        self.assertFalse(self.directory.exists())


if __name__ == "__main__":
    unittest.main()
