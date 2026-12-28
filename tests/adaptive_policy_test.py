"""Bounded policy and native Runtime integration. Timing rows are test fixtures."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import axon
import axon_adaptive as api
import numpy as np


def candidate(route, p, **opts):
    return api.Candidate(route, 200, p, p+20, 128, correct=True, ordered=True, available=True, **opts)


BASE = candidate("cpu", 100)
FAST = candidate("direct", 70)
LIMITS = dict(calls=32, device_bytes=4096, pinned_bytes=1024, bar_bytes=65536)
IDENTITY = dict(app="batch", graph="a"*64, dtype="f32", shape=[3, 4, 1], workload="fixed",
                device="private-device", driver="123", abi="22", topology="local", calls=32)
KEY = api.workload_key(**IDENTITY)


class Selection(unittest.TestCase):
    def test_budget_and_risk(self):
        def pick(*alts, **changes):
            return api.choose(BASE, alts, **(dict(LIMITS, mode="tune") | changes))
        dma = candidate("dma", 60, device_bytes=4096)
        mapped = candidate("mapped", 45, pinned_bytes=1024)
        gdr = candidate("gdr", 42, device_bytes=4096, bar_bytes=65536)
        staged = candidate("staged", 50, device_bytes=4096, pinned_bytes=64)
        self.assertIs(pick(dma, staged), staged)
        self.assertIs(pick(dma, replace(staged, device_bytes=0)), dma)
        self.assertIs(pick(dma, replace(staged, pinned_bytes=0)), dma)
        self.assertIs(pick(dma, mapped, gdr), gdr)
        self.assertIs(pick(dma, mapped, gdr, bar_bytes=65535), mapped)
        self.assertIs(pick(dma, mapped, pinned_bytes=1023), dma)
        self.assertIs(pick(dma, mapped, gdr, device_bytes=4095, pinned_bytes=0), BASE)
        for c in (replace(dma, setup_ns=100000), replace(dma, p99_ns=121),
                  replace(dma, p99_ns=50), replace(dma, device_bytes=0),
                  replace(gdr, bar_bytes=0), replace(gdr, ordered=False),
                  replace(dma, available=False), replace(dma, correct=1),
                  replace(dma, queue_ns=90, cpu_ns=40), replace(dma, n=127),
                  replace(dma, setup_ns=True), replace(dma, p50_ns=float("nan")),
                  replace(dma, misses=1), replace(dma, transfer_ns=2**64),
                  replace(mapped, pinned_bytes=0), replace(FAST, route="not_known")):
            self.assertIs(pick(c), BASE)
        split = candidate("split", 50, cpu_ns=80, gpu_ns=70, device_bytes=4096,
                          queue_ns=10, transfer_ns=12, overlap_ns=70)
        self.assertIs(pick(split), split)
        self.assertIs(pick(replace(split, overlap_ns=0)), BASE)
        self.assertIs(pick(replace(split, overlap_ns=100)), BASE)
        self.assertIs(pick(dma, deadline_ns=79), BASE)
        self.assertIs(pick(replace(dma, cpu_ns=90), deadline_ns=85), BASE)
        self.assertIs(pick(replace(dma, p50_ns=101, p99_ns=102, setup_ns=1)), BASE)
        self.assertIs(pick(replace(dma, cpu_ns=2**62, gpu_ns=2**62)), BASE)
        self.assertIs(pick(replace(dma, bar_bytes=65536)), BASE)
        self.assertIs(pick(replace(gdr, bar_bytes=65535)), BASE)
        self.assertIs(pick(dma, dma), BASE)
        self.assertIs(pick(*[FAST]*17), BASE)
        self.assertIs(pick(FAST, realtime=True), BASE)
        for mode in ("off", "observe", "apply", "other"):
            self.assertIs(pick(dma, mode=mode), BASE)
        self.assertIs(pick(replace(FAST, setup_ns=250), calls=1), BASE)
        self.assertEqual(pick(replace(FAST, setup_ns=250)).route, FAST.route)

    def test_cuda_identity_with_mock_device(self):
        rt = SimpleNamespace(realtime=False, deadline_us=None, policy="auto",
                             _budgets=(0,4096), memory_limit=65536, _panel_enabled=False)
        data = dict(gpu=dict(device_key="fixture", driver="mock"), topology=dict(numa_node=0))
        x = np.empty((512, 4), dtype="f")
        a, b = (SimpleNamespace(dtype=x.dtype, shape=s) for s in ((4, 8), (8, 2)))
        kw = dict(app="fixture", graph="e"*64, dtype="f32", shape=[512,4,8,2],
                  workload="staged", calls=1000)
        extra = dict(staged=(x,a,b), graph_mode="chained")
        with patch("_axon_transfer.environment", return_value=data):
            bare = api.cuda_key(rt, **kw)
            whole = api.cuda_key(rt, **kw, **extra)
            self.assertNotEqual(bare, whole)
            with patch("_axon_transfer.select", return_value=("tile_in",4096,"reviewed")):
                tile = api.cuda_key(rt, **kw, **extra)
                self.assertNotEqual(whole, tile)
            for r in (("whole",0,"invalid"), ("whole",0,"environment_mismatch"),
                      ("tile_in",4096,"unmatched"), ("tile_in",5,"reviewed")):
                with patch("_axon_transfer.select", return_value=r), self.assertRaises(ValueError):
                    api.cuda_key(rt, **kw, **extra)
            with self.assertRaises(ValueError):
                api.cuda_key(rt, **(kw | dict(shape=[512,4,8,1])), **extra)

    def test_exact_identity(self):
        for field in IDENTITY:
            changed = {"shape": [4,3,1], "graph": "f"*64, "dtype": "f64", "calls": 33}
            new = api.workload_key(**(IDENTITY | {field: changed.get(field, "other")}))
            self.assertNotEqual(KEY, new)
        self.assertNotEqual(KEY, api.workload_key(**IDENTITY, version=2))
        for bad in (dict(device=""), dict(topology="unknown"), dict(abi=""), dict(calls=True)):
            with self.assertRaises(ValueError):
                api.workload_key(**(IDENTITY | bad))


class Store(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.path = self.root / (KEY+".json")

    def commit(self, alt=FAST, **kw):
        opts = dict(LIMITS, train_id="1"*64, holdout_id="2"*64,
                    holdout=(BASE, alt), mode="tune")
        return api.publish(self.root, KEY, BASE, [alt], **(opts | kw))

    def load(self, **kw):
        return api.resolve(self.root, KEY, "cpu",
                           **(dict(LIMITS, mode="apply", allowed=("cpu","direct","dma")) | kw))

    def test_holdout_and_expiry(self):
        self.assertEqual(self.load(), "cpu")
        self.assertIsNone(self.commit(mode="observe"))
        self.assertIsNone(self.commit(holdout_id="1"*64))
        self.assertIsNone(self.commit(holdout=(BASE, replace(FAST, p99_ns=121))))
        self.assertIsNone(self.commit(holdout=(BASE, replace(FAST, ordered=False))))
        self.assertIsNone(self.commit(holdout=(replace(BASE, n=7), replace(FAST, n=7))))
        self.assertIsNone(self.commit(holdout=(BASE, candidate("prepared", 50))))
        self.assertFalse(self.path.exists())
        with patch("axon_adaptive.time.time", return_value=10000):
            self.assertEqual(self.commit(ttl_s=30), "direct")
            self.assertEqual(self.load(), "direct")
            self.assertEqual(self.load(calls=31), "cpu")
            self.assertEqual(self.load(mode="observe"), "cpu")
            self.assertEqual(self.load(allowed=("cpu",)), "cpu")
            self.assertEqual(self.load(deadline_ns=100), "cpu")
            self.assertEqual(self.load(realtime=True), "cpu")
        with patch("axon_adaptive.time.time", return_value=10030):
            self.assertEqual(self.load(), "cpu")
        with patch("axon_adaptive.time.time", return_value=9999):
            self.assertEqual(self.load(), "cpu")

    def test_corrupt_and_rollback(self):
        self.commit()
        self.commit(candidate("dma", 40, device_bytes=2048))
        self.assertNotIn("private-device", self.path.read_text())
        self.assertEqual(self.load(), "dma")
        self.assertEqual(self.load(device_bytes=2047), "cpu")
        self.assertTrue(api.rollback(self.root, KEY, mode="apply"))
        self.assertEqual(self.load(), "direct")
        self.assertFalse(api.rollback(self.root, KEY))
        self.assertTrue(api.rollback(self.root, KEY, mode="apply"))
        self.assertEqual(self.load(), "cpu")
        self.commit()
        old = self.path.read_bytes()
        record = json.loads(old)
        record["current"]["holdout"][1]["route"] = "gdr"
        record["fingerprint"] = api.fingerprint(record)
        for bad in (b"[]", b"x"*20000, old[:-1], old.replace(b"direct", b"dma"),
                    b'{"schema":"duplicate",'+old[1:], json.dumps(record).encode()):
            self.path.write_bytes(bad)
            self.assertEqual(self.load(), "cpu")
        self.path.write_bytes(old)
        self.path.chmod(0o644)
        self.assertEqual(self.load(), "cpu")
        other = self.path.rename(self.root/"other")
        other.chmod(0o600)
        self.path.symlink_to(other)
        self.assertEqual(self.load(), "cpu")
        with self.assertRaises(OSError):
            self.commit()
        self.assertEqual(other.read_bytes(), old)

    def test_failed_replace_and_readers(self):
        self.commit()
        old = self.path.read_bytes()
        with patch("axon_adaptive.os.replace", side_effect=OSError("fixture")):
            with self.assertRaises(OSError):
                self.commit()
        self.assertEqual(self.path.read_bytes(), old)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        def write(i):
            return self.commit() if i%2 else self.commit(candidate("dma", 50, device_bytes=1024))
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(write, i) for i in range(8)]
            for _ in range(20):
                self.assertIn(self.load(), ("cpu", "dma", "direct"))
            for f in futures:
                self.assertIn(f.result(), ("dma", "direct"))
        self.assertIn(self.load(), ("dma", "direct"))

    def test_cpu_sessions(self):
        for dtype in ("f", "d"):
            rt = axon.Runtime(profile="off", device="cpu")
            a = np.arange(21, dtype=dtype).reshape(3, 7)
            b = np.ones((7, 1), dtype)
            out = np.full((3, 1), -1, dtype)
            def session(**opts):
                args = dict(app="session", root=self.root, calls=32, samples=100, reference=a@b)
                return api.profile_matmul(rt, a, b, out, **(args | opts))
            self.assertIsNone(session())
            self.assertTrue((out == -1).all())
            observed = session(mode="observe")
            self.assertIsNone(observed["alternative"])
            self.assertEqual(len(observed["raw_ns"]["cpu"]), 100)
            for calls, method in ((1, "prepared"), (32, "direct")):
                first = session(mode="tune", calls=calls)
                a *= -1
                second = session(mode="tune", calls=calls)
                self.assertNotEqual(first["run_id"], second["run_id"])
                self.assertEqual(first["key"], second["key"])
                self.assertEqual(first["alternative"].route, method)
                self.assertGreater(first["alternative"].setup_ns, first["lookup_ns"])
                self.assertEqual(first["alternative"].p99_ns, sorted(first["raw_ns"][method])[98])
                np.testing.assert_array_equal(out, a@b)
            self.assertFalse(list(self.root.iterdir()))
            for kw in (dict(samples=99), dict(samples=4097),
                       dict(reference=out), dict(reference=a@b + 1)):
                with self.assertRaises(ValueError):
                    session(mode="tune", **kw)
            for option in (dict(realtime=True), dict(tune_kernels=True), dict(calibrate=True)):
                rt = axon.Runtime(profile="off", device="cpu", **option)
                with self.assertRaises(ValueError):
                    session(mode="tune")

    def test_real_runtime(self):
        rt = axon.Runtime(profile="off", device="cpu")
        a = np.ones((11, 7), "f")
        b = np.ones((7, 3), "f")
        out = np.empty((11, 3), "f")
        kw = dict(app="unit", calls=32)
        key = api.matmul_key(rt, a, b, out, **kw)
        def prepare():
            return api.prepare_matmul(rt, a, b, out, **kw, root=self.root, mode="apply")
        plan = prepare()
        self.assertEqual(plan.method, "prepared")
        self.assertEqual(api.publish(self.root, key, BASE, [FAST], train_id="e"*64,
                         holdout_id="f"*64, holdout=(BASE,FAST), mode="tune", **LIMITS), "direct")
        bound = prepare()
        self.assertEqual((bound.method,plan.method), ("direct","prepared"))
        self.assertTrue(api.rollback(self.root, key, mode="apply"))
        self.assertEqual(prepare().method, "prepared")
        for n, p in enumerate((plan, bound), 1):
            a.fill(n)
            with patch("axon_adaptive.resolve", side_effect=AssertionError("hot-path lookup")):
                self.assertIs(p.execute(), out)
            np.testing.assert_array_equal(out, a @ b)
        out.flags.writeable = False
        with self.assertRaises(ValueError):
            api.matmul_key(rt, a, b, out, **kw)


def buf(i, v=1):
    return dict(id=i, generation=1, version=v)


def product(seq, x, y, *, gpu=0, w=1, v=1):
    return dict(sequence=seq, begin_ns=seq*100, end_ns=seq*100+80, deadline_ns=0, kind=1,
                op=2, failed=False, bound=False, bits=32, rows=4, inner=4, columns=2, stride=2,
                cpu_rows=4-gpu, gpu_rows=gpu, device=0 if gpu else -1,
                input=buf(x), output=buf(y,v), gpu_weights=buf(2,w), cpu_weights=buf(3))


class Graph(unittest.TestCase):
    def test_lifetime(self):
        def life(seq, i, kind):
            return dict(sequence=seq, begin_ns=seq*100, end_ns=seq*100+10, deadline_ns=0,
                        op=1, failed=False, bytes=32 if kind==3 else 0, output=buf(i), kind=kind)
        events = [life(1,2,3), product(2,1,2), product(3,2,3), life(4,2,4),
                  life(5,4,3), product(6,3,4), product(7,4,5), life(8,4,4)]
        def inspect():
            return api.analyze(events, seen=len(events), dropped=0, transient=[(2,1),(4,1)])
        result = inspect()
        self.assertEqual(len(result["alias_hints"]), 1)
        self.assertTrue(any(edge[-1]=="RAW" for edge in result["dependencies"]))
        self.assertTrue(result["reuse_distances"])
        self.assertFalse(api.analyze(events, seen=8, dropped=0)["alias_hints"])
        prior = result["graph"]
        events[1]["input"]["id"] = 9
        self.assertEqual(inspect()["graph"],prior)
        events[1]["op"] = 99
        self.assertNotEqual(inspect()["graph"],prior)
        events[1]["bound"] = True
        with self.assertRaises(ValueError):
            inspect()
        events[1]["bound"] = False
        events.pop()
        with self.assertRaises(ValueError):
            inspect()

    def test_patch_and_prefetch(self):
        events = [product(1,1,2,gpu=4), product(2,1,2,gpu=4,w=2), product(3,1,3),
                  product(4,1,2,gpu=4,w=2,v=2)]
        events[1].update(kind=2, bytes=8, offset=16, cpu_weights=buf(0))
        def inspect(cost):
            return api.analyze(events, seen=4, dropped=0, copy_ns={(0,8):cost})
        result = inspect(20)
        self.assertEqual(result["dirty"][0][-2:], (16,8))
        shard = result["buffers"][result["dirty"][0][1]]
        self.assertEqual((shard["write_bytes"], shard["read_bytes"]), (8, 128))
        self.assertEqual(result["prefetch_hints"][0]["before"], 4)
        self.assertFalse(inspect(2000)["prefetch_hints"])
        self.assertFalse(inspect(81)["prefetch_hints"])
        self.assertEqual({e[-1] for e in result["dependencies"]}, {"WAR","WAW","RAW"})
        events[-1]["gpu_weights"]["version"] = 1
        with self.assertRaises(ValueError):
            inspect(20)
        events[1]["bytes"] = 128
        with self.assertRaises(ValueError):
            inspect(20)

    def test_external_update(self):
        first, next_row = product(1,1,2), product(2,1,2,v=2)
        next_row["input"]["version"] = 2
        result = api.analyze([first, next_row], seen=2, dropped=0)
        self.assertEqual([edge[-1] for edge in result["dependencies"]], ["WAW"])
        next_row["input"] = buf(2,2)
        next_row["output"] = buf(3)
        with self.assertRaises(ValueError):
            api.analyze([first, next_row], seen=2, dropped=0)

    def test_incomplete(self):
        e=product(1,1,2)
        for trace,seen,dropped in (([{}],1,0),([e],1,1),([e],2,0),([e,e],2,0),([e]*4097,4097,0),
                                   ([dict(e, failed=True)],1,0),([dict(e, output=buf(1))],1,0),
                                   ([e,product(2,1,2)],2,0)):
            with self.assertRaises(ValueError):
                api.analyze(trace, seen=seen, dropped=dropped)


class ObservedMatmul(unittest.TestCase):
    def matrices(self, bits=np.float32):
        w = np.arange(24, dtype=bits).reshape(6, 4).copy()
        x = np.arange(8, dtype=bits).reshape(4, 2).copy()
        out = np.empty((6, 2), dtype=bits)
        w.flags.writeable = False
        return w, x, out

    def test_native_observer_lifetime(self):
        for bits in (np.float32, np.float64):
            for method in ("direct", "prepared"):
                w, x, y = self.matrices(bits)
                rt = axon.Runtime(device="cpu", profile="off")
                plan = rt.prepare_matmul(w, x, y, expected_calls=256, method=method)
                watch = api.observe_plan(plan, capacity=4, op=27)
                del rt, plan
                for i in range(4):
                    x[:] += i
                    self.assertIs(watch.execute(), y)
                    np.testing.assert_array_equal(w @ x, y)
                seen, dropped, text = watch.finish()
                self.assertEqual((seen, dropped), (4, 0))
                events = [json.loads(line) for line in text.splitlines()]
                report = api.analyze(events, seen=seen, dropped=dropped)
                self.assertEqual(len(report["reuse_distances"]), 3)
                self.assertEqual([e["op"] for e in events], [27]*4)
                self.assertTrue(all(e["bits"] == 8*w.itemsize for e in events))
                self.assertNotIn(str(w.ctypes.data), text)
                self.assertEqual(watch.finish(), (seen, dropped, text))
                with self.assertRaises(RuntimeError):
                    watch.execute()

    def test_sampling_failure_and_exhaustion(self):
        w, x, y = self.matrices()
        plan = axon.prepare_matmul(w, x, y)
        for opts in (dict(sample_every=0), dict(op=True), dict(capacity=1),
                     dict(capacity=7), dict(capacity=8192)):
            with self.assertRaises(ValueError):
                api.observe_plan(plan, **opts)
        watch = api.observe_plan(plan, capacity=2, sample_every=2)
        for _ in range(7):
            watch.execute()
        seen, dropped, lines = watch.finish()
        self.assertEqual((seen, dropped), (7, 2))
        events = [json.loads(line) for line in lines.splitlines()]
        self.assertEqual([e["sequence"] for e in events], [1, 3])
        with self.assertRaises(ValueError):
            api.analyze(events, seen=seen, dropped=dropped)
        sparse = api.observe_plan(plan, sample_every=3)
        sparse.execute()
        w.flags.writeable = True
        with self.assertRaises(ValueError):
            sparse.execute()
        self.assertEqual(sparse.finish()[:2], (2, 0))
        w.flags.writeable = False
        watch = api.observe_plan(plan)
        w.flags.writeable = True
        with self.assertRaises(ValueError):
            api.observe_plan(plan)
        with self.assertRaises(ValueError):
            watch.execute()
        w.flags.writeable = False
        y.flags.writeable = False
        with self.assertRaises(ValueError):
            watch.execute()
        self.assertTrue(all(json.loads(s)["failed"] for s in watch.finish()[2].splitlines()))
        y.flags.writeable = True
        self.assertIs(plan.execute(), y)


if __name__ == "__main__":
    unittest.main()
