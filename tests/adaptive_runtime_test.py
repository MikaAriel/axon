"""Actual Runtime dispatch and receipt lifecycle. Synthetic timing fixtures only."""
import gc
import json
import os
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import axon
import axon_adaptive as api


class RuntimeIndex(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = api.Profiles(self.root, "fixture")
        self.a = np.arange(80, dtype="f").reshape(16, 5)
        self.a.flags.writeable = False
        self.b = np.ones((5, 5), dtype="f")
        self.out = np.empty_like(self.a)
        self.key = api.matmul_key(axon.Runtime(profile="off"), self.a, self.b, self.out,
                                  app="fixture", calls=32)

    def publish(self, state="fresh", ttl=1000, key=None, winner="direct"):
        key = key or self.key
        def run(i, name, ns):
            c = api.Candidate(name, 300, ns, ns, 32, correct=True, available=True, ordered=True)
            return api.TotalRun(c, ns*32+300, ns, key, i, state, warm_p50_ns=ns)
        pairs = [(run(i, "cpu", 200), run(i, winner, 100)) for i in range(1, 8)]
        self.assertEqual(api.publish_total(
            self.root, key, pairs[:1], pairs[1:], state=state, calls=32, pinned_bytes=0,
            device_bytes=0, ttl_s=ttl, mode="tune"), winner)

    def prepare(self, rt, **kw):
        return rt.prepare_matmul(self.a, self.b, self.out, expected_calls=32, **kw)

    def test_load_once_reload_and_expiry(self):
        rt = axon.Runtime(self.config)
        self.assertEqual(rt.adaptive_status["status"], "empty")
        self.publish("new_shape")
        self.assertEqual(self.prepare(rt).method, "prepared")
        self.assertEqual(rt.reload_adaptive(), dict(status="loaded", generation=2, rules=1))
        p = self.prepare(rt)
        self.assertEqual((p.method, rt.last_selection["reason"]), ("direct", "adaptive_total"))
        with patch.object(api, "_read", side_effect=AssertionError), patch.object(
                api, "matmul_key", side_effect=AssertionError):
            self.assertEqual(self.prepare(rt).method, "direct")
            for _ in range(10):
                self.assertIs(p.execute(), self.out)
        np.testing.assert_array_equal(self.out, self.a @ self.b)
        with patch.object(api.time, "time", return_value=api.time.time()+1001):
            self.assertEqual(self.prepare(rt).method, "prepared")
        for path in self.root.iterdir():
            path.write_bytes(b"{}")
        self.assertEqual(rt.reload_adaptive()["status"], "unavailable")
        self.assertEqual(self.prepare(rt).method, "prepared")
        self.assertIs(p.execute(), self.out)

    def test_fresh_not_replayed_after_direct_or_reload(self):
        self.publish()
        rt = axon.Runtime(self.config)
        self.assertEqual(self.prepare(rt).method, "direct")
        rt.reload_adaptive()
        self.assertEqual(self.prepare(rt).method, "prepared")
        self.assertEqual(self.prepare(axon.Runtime(self.config, cache_size=0)).method, "prepared")
        with patch.dict(os.environ, {"OMP_NUM_THREADS":"127"}):
            self.assertEqual(self.prepare(axon.Runtime(self.config)).method, "prepared")

    def test_binding_and_configuration(self):
        self.publish()
        rt = axon.Runtime(self.config)
        self.assertEqual(self.prepare(rt).method, "direct")
        # A memoized descriptor cannot exempt the binding from native checks.
        self.out.flags.writeable = False
        with self.assertRaises((TypeError, ValueError)):
            self.prepare(rt)
        self.out.flags.writeable = True
        with self.assertRaises((TypeError, ValueError)):
            rt.prepare_matmul(self.a, self.b, self.a, expected_calls=32)
        with self.assertRaises((TypeError, ValueError)):
            rt.prepare_matmul(self.a, self.b, self.out[:, ::-1], expected_calls=32)
        with patch.dict(os.environ, {"OMP_NUM_THREADS":"127"}):
            self.assertEqual(self.prepare(rt).method, "prepared")
        for kw in (dict(method="prepared"), dict(provider="axon"), dict(device="cpu")):
            self.assertEqual(self.prepare(axon.Runtime(self.config), **kw).method, "prepared")
        self.assertEqual(self.prepare(axon.Runtime(self.config, memory_limit="1MiB")).method, "prepared")
        self.assertEqual(self.prepare(axon.Runtime(api.Profiles(self.root, "fixture", 2))).method,
                         "prepared")
        for kw in (dict(realtime=True), dict(deadline_us=20), dict(device="auto"),
                   dict(tune_kernels=True), dict(cache_only=True), dict(policy="latency")):
            with self.assertRaises(ValueError):
                axon.Runtime(self.config, **kw)
        with self.assertRaises(ValueError):
            axon.Runtime(profile="off").reload_adaptive()

    def test_no_fixed_rule_for_expression_or_chain(self):
        self.publish()
        rt = axon.Runtime(self.config)
        with patch.object(api._ProfileIndex, "lookup", side_effect=AssertionError):
            chain = rt.prepare_chain([self.a, self.b], self.out, expected_calls=32)
            np.testing.assert_array_equal(chain.execute(), self.a @ self.b)
            plan = rt.prepare(lambda a, b: a @ b, self.a, self.b, expected_calls=32)
            changed = self.a.copy() + 1
            np.testing.assert_array_equal(plan(changed, self.b, out=changed),
                                          (self.a + 1) @ self.b)

    def test_directory_limit_no_follow_and_lifetime(self):
        self.publish()
        rt = axon.Runtime(self.config)
        p = self.prepare(rt)
        ref = weakref.ref(self.a)
        del p, self.a
        gc.collect()
        self.assertIsNone(ref())
        file, = self.root.iterdir()
        link = self.root / ("0"*64+".json")
        link.symlink_to(file)
        self.assertEqual(rt.reload_adaptive()["status"], "unavailable")
        link.unlink()
        for i in range(128):
            (self.root/str(i)).touch()
        self.assertEqual(rt.reload_adaptive()["status"], "unavailable")

    def test_parallel_reload_and_new_bindings(self):
        self.publish()
        rt = axon.Runtime(self.config)
        def bind(i):
            if i % 2 == 0:
                rt.reload_adaptive()
            # Never race an external write to the same output.
            dest = np.empty_like(self.a)
            p = rt.prepare_matmul(self.a, self.b, dest, expected_calls=32)
            return np.array_equal(p.execute(), self.a @ self.b)
        with ThreadPoolExecutor(4) as executor:
            self.assertTrue(all(executor.map(bind, range(24))))
        self.assertEqual(rt.adaptive_status["generation"], 13)

    def test_observation_windows_and_loss(self):
        plan = self.prepare(axon.Runtime(profile="off"))
        for interval in (1, 31, 127, 511):
            watch = api.observe_plan(plan, capacity=8, sample_every=interval)
            for _ in range(513):
                self.assertIs(watch.execute(), self.out)
            seen, dropped, raw = watch.finish()
            events = [json.loads(s) for s in raw.splitlines()]
            indices = list(range(1, 514, interval))
            self.assertEqual((seen, dropped), (513, max(0, len(indices)-8)))
            self.assertEqual([e["sequence"] for e in events], indices[:8])
            self.assertTrue(all(0 < e["begin_ns"] <= e["end_ns"] for e in events))
            self.assertIs(plan.execute(), self.out)
            self.assertEqual(watch.finish()[2], raw)


if __name__ == "__main__":
    unittest.main()
