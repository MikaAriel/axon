"""Offline transfer evidence, exact selection and installation regressions."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_gpu_transfer as bench
from benchmark_gpu_transfer import policy


def block(calls=1000, tile=4096):
    return dict(ns=[80 if tile else 100]*calls, thread_ns=10, setup_ns=10, pinned_bytes=65536,
                exchanges=calls, verified=calls, upload_bytes=calls*32768, download_bytes=calls*16384,
                tile_bytes=tile, route="tile_in" if tile else "whole", replays=0)


class TransferPolicyTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = Path(root.name)
        self.path = self.directory / "777.json"
        self.ctx = Mock()
        self.ctx.diagnostics.return_value = json.dumps(dict(cuda=dict(device_key="777")))
        self.rt = SimpleNamespace(_panel_enabled=True, realtime=False, deadline_us=None,
                                  _only=False, policy="auto", pool=None, cuda=self.ctx,
                                  _budgets=(0, 4 << 20), memory_limit=2**30)
        self.args = [np.zeros((1024, 8), dtype="f"),
                     SimpleNamespace(shape=(8, 32), dtype=np.dtype("f")),
                     SimpleNamespace(shape=(32, 4), dtype=np.dtype("f"))]
        self.spec = dict(slots=1, mode="chained", expected_calls=1000)
        self.key = policy.key(self.rt, self.args, **self.spec)
        self.env = dict(gpu=dict(device_key="777"), host=dict(cpus=[1]),
                        source=policy.source_id(), extension="b"*64, topology={"numa_node": "0"})
        for p in (patch.dict(os.environ, AXON_TRANSFER_PROFILE_DIR=root.name),
                  patch.object(policy, "environment", return_value=self.env)):
            p.start()
            self.addCleanup(p.stop)

    def observation(self, boot=1, auto=False):
        trials = []
        for seed in (boot*2+1, boot*2+2):
            pairs = [dict(first="trial" if i%2 else "base", base=block(tile=0), trial=block())
                     for i in range(6)]
            trials.append(dict(seed=seed, pairs=pairs))
        return policy.seal(dict(schema=bench.OBSERVATION, revision=policy.REVISION,
                                key=self.key, route="tile_in", tile_bytes=4096,
                                tools=bench.tool_id(), boot=policy.digest(boot),
                                environment=self.env, automatic=auto, trials=trials,
                                deadline_us=None))

    def fixture(self, first=1):
        records = [self.observation(i) for i in range(first, first+3)]
        audit = self.observation(first+3, True)
        table = bench.table_for(records, audit["fingerprint"])
        review = policy.seal(dict(schema=bench.REVIEW, observations=records,
                                  confirmation=dict(seed=222, block=block()),
                                  miss=block(999, 0), audit=audit, execution=table["fingerprint"]))
        return review, table

    def select(self, **change):
        return policy.select(self.rt, self.args, **{**self.spec, **change})

    def test_exact_select(self):
        doc, table = self.fixture()
        self.assertEqual(self.select()[-1], "missing")
        self.path.write_text(json.dumps(table))
        self.assertEqual(self.select(), ("tile_in", 4096, "reviewed"))
        for change in (dict(expected_calls=999), dict(slots=2), dict(mode="replay"),
                       dict(output="private"), dict(ownership="borrowed")):
            self.assertEqual(self.select(**change)[0], "whole")
        with patch.object(policy, "environment", return_value={**self.env, "host": {"cpus": [0]}}):
            self.assertEqual(self.select()[-1], "environment_mismatch")
        self.rt.memory_limit //= 2
        self.assertEqual(self.select()[-1], "unmatched")
        self.rt.memory_limit *= 2
        self.args[0].flags.writeable = False
        self.assertEqual(self.select()[0], "whole")
        self.args[0] = np.zeros((2048, 8), dtype="f")
        self.assertEqual(self.select()[0], "whole")

    def test_no_device_access_if_disabled(self):
        for attr, value in (("_panel_enabled", False), ("_only", True), ("pool", object()),
                            ("deadline_us", 10), ("policy", "latency"), ("realtime", True)):
            with patch.object(self.rt, attr, value):
                self.assertEqual(self.select(), ("whole", 0, "disabled"))
        self.ctx.diagnostics.assert_not_called()

    def test_invalid_profiles_fail_closed(self):
        _, table = self.fixture()
        rule = table["rules"][0]
        for change in (dict(boots=rule["boots"][:2]), dict(route="tile_private"),
                       dict(tile_bytes=1024), dict(tile_bytes=8192), dict(audit="0"*64)):
            bad = policy.seal({**table, "rules": [{**rule, **change}]})
            self.path.write_text(json.dumps(bad))
            self.assertEqual(self.select(), ("whole", 0, "invalid"))
        self.path.write_text("{")
        self.assertEqual(self.select()[-1], "invalid")
        self.path.write_text(json.dumps(self.observation()))
        self.assertEqual(self.select()[-1], "invalid")

    def test_changed_sample_and_rejected_tail(self):
        doc = self.observation()
        self.assertTrue(bench.score(doc)["passed"])
        doc["deadline_us"] = 1
        for pair in doc["trials"][0]["pairs"]:
            pair["trial"]["ns"][:11] = [2000]*11
        with self.assertRaises(ValueError):
            bench.score(doc)
        result = bench.score(policy.seal(doc))
        self.assertFalse(result["passed"])
        self.assertIn("p99", result["reports"][0]["rejected"])
        self.assertIn("deadline", result["reports"][0]["rejected"])
        doc["trials"][0]["pairs"][0]["trial"]["ns"].pop()
        with self.assertRaises(ValueError):
            bench.score(policy.seal(doc))

    def test_repeated_boot_reused_seed_and_wrong_route(self):
        doc, table = self.fixture()
        self.assertEqual(bench.verify(doc), table)
        records = doc["observations"]
        with self.assertRaises(ValueError):
            bench.reviewed(records[:2])
        with self.assertRaises(ValueError):
            bench.reviewed([*records[:2], records[0]])
        repeated = dict(records[2], trials=records[0]["trials"])
        with self.assertRaises(ValueError):
            bench.reviewed([*records[:2], policy.seal(repeated)])
        for field, value in (("automatic", False), ("trials", records[0]["trials"])):
            bad = policy.seal({**doc["audit"], field: value})
            with self.assertRaises(ValueError):
                bench.verify(policy.seal({**doc, "audit": bad}))
        doc["miss"]["route"] = "tile_in"
        with self.assertRaises(ValueError):
            bench.verify(policy.seal(doc))

    def test_atomic_install_and_restore(self):
        first, table = self.fixture()
        second, replacement = self.fixture(first=10)
        bench.install([first], self.directory, False)
        self.assertEqual(self.select()[0], "tile_in")
        with self.assertRaises(ValueError):
            bench.install([second], self.directory, False)
        self.assertEqual(bench.read(self.path), table)
        result = bench.install([second], self.directory, True)
        self.assertEqual(bench.read(self.path), replacement)
        self.assertEqual(result["previous"], table["fingerprint"])
        old = self.directory / "history" / "777" / (result["previous"]+".json")
        bench.publish(self.directory, "777", bench.read(old), replace=True)
        self.assertEqual(bench.read(self.path), table)
        with self.assertRaises(ValueError):
            bench.install([first, first], self.directory, True)
        self.assertEqual(bench.read(self.path), table)


if __name__ == "__main__":
    unittest.main()
