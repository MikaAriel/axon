"""Offline input benchmark contracts. These tests never create a CUDA context."""

import contextlib
import io
import os
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

import train_input as t
import train_input_verify as verify


class Inputs(unittest.TestCase):
    def test_bounds(self):
        for argv in (
            ["--samples", "1280"],
            ["--samples", "1408"],
            ["--samples", "50000"],
            ["--epochs", "3"],
            ["--workers", "3"],
            ["--batches", "32", "32"],
        ):
            with (
                self.subTest(argv=argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                t.cli(argv)
        self.assertEqual(t.cli([]).batches, [32, 128])

    def test_fixture(self):
        for seed in range(7731, 7736):
            raw, basis, exact, labels = t.fixture(4099, seed)
            self.assertEqual(raw.shape, (4099 + t.HOLDOUT, t.INPUTS))
            self.assertEqual(basis.shape, (t.INPUTS, t.FEATURES))
            self.assertEqual(labels.dtype, np.dtype("int64"))
            self.assertEqual(exact.dtype, np.dtype("float32"))
            np.testing.assert_array_equal(raw @ basis, exact)
            self.assertEqual(t.digest(raw, basis, exact, labels), t.digest(*t.fixture(4099, seed)))
        with self.assertRaises(ValueError):
            t.digest(np.array([np.nan]))

    def test_native_changes_and_partial_batches(self):
        try:
            import axon
        except ModuleNotFoundError:
            self.skipTest("build the Python extension to check AXON plans")
        raw, basis, exact, _ = t.fixture(4099, 7731)
        for batch in (32, 128):
            slots = [np.zeros((batch, t.FEATURES), np.float32) for _ in range(t.RING)]
            plans = {n: t.Projection(axon, basis, slots, n) for n in (batch, 4099 % batch)}
            for i, start in enumerate(range(0, 4099, batch)):
                data = raw[start : min(4099, start + batch)]
                slot = i % t.RING
                plans[len(data)].execute(data, slot)
                np.testing.assert_array_equal(
                    slots[slot][: len(data)], exact[start : start + len(data)]
                )

    def test_order(self):
        t.validate_ids([np.arange(4), np.arange(4, 7)], 7, 4)
        for batches in (
            ([0, 1, 2, 3], [5, 4, 6]),
            ([0, 1, 2, 3], [3, 4, 5]),
            ([0, 1, 2, 3],),
            ([0, 1, 2], [3, 4, 5, 6]),
        ):
            with self.assertRaises(ValueError):
                t.validate_ids(batches, 7, 4)

    def test_reject_inconsistent_training(self):
        rows = [
            dict(
                route=r,
                audit_sha256="x",
                weights_sha256="y",
                history=[dict(updates=5, accuracy=1, last_batch_loss=0.4, validation_loss=0.4)],
            )
            for r in t.ROUTES
        ]
        t.check_matched(rows)
        with self.assertRaises(ValueError):
            t.check_matched(rows[1:])
        for key in (
            "audit_sha256",
            "weights_sha256",
            "route",
            "updates",
            "accuracy",
            "last_batch_loss",
            "validation_loss",
        ):
            altered = deepcopy(rows)
            record = altered[-1]
            (record if key in record else record["history"][0])[key] = None
            with self.subTest(field=key), self.assertRaises(ValueError):
                t.check_matched(altered)

    def test_guard(self):
        for display, other, error in [(0, False, 0), (1, False, 0), (0, True, 0), (0, False, 7)]:
            nv = Mock()
            nv.nvmlInit_v2.return_value = 0
            nv.nvmlDeviceGetHandleByUUID.return_value = 0

            def active(_, ref):
                ref._obj.value = display
                return 0

            def process(_, ref, buf):
                ref._obj.value = 1
                buf[0] = os.getpid() + int(other)
                return error

            nv.nvmlDeviceGetDisplayActive.side_effect = active
            nv.nvmlDeviceGetComputeRunningProcesses_v3.side_effect = process
            nv.nvmlDeviceGetGraphicsRunningProcesses_v3.side_effect = process
            with (
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES="mock"),
                patch.object(t.ct, "CDLL", return_value=nv),
            ):
                if display or other or error:
                    with self.assertRaises(RuntimeError):
                        t.guard()
                else:
                    t.guard()
                nv.nvmlShutdown.assert_called_once()

    def test_reuse_waits_before_overwrite(self):
        # Simulate deferred H2D reads. No tensor library or driver is involved.
        raw, basis, exact, _ = t.fixture(19, 7731)
        pending = []
        complete = []

        class Buffer:
            def __init__(self, array):
                self.data = array

            def __getitem__(self, index):
                return Buffer(self.data[index])

            def __len__(self):
                return len(self.data)

            def cuda(self, non_blocking):
                pending.append(self.data)
                return self

            def numpy(self):
                return self.data

            def is_pinned(self):
                return True

        class Fence:
            def record(self):
                self.src = pending.pop()

            def synchronize(self):
                complete.append(self.src.copy())

        fake = NS(
            from_numpy=Buffer,
            cuda=NS(Event=Fence),
            float32=np.float32,
            empty=lambda shape, dtype, pin_memory: Buffer(np.empty(shape, dtype)),
        )
        labels = NS(cuda=lambda non_blocking: None, is_pinned=lambda: True)
        loader = [(Buffer(raw[i : min(19, i + 4)]), labels, None) for i in range(0, 19, 4)]
        pipe = t.Pipeline(fake, None, "numpy", loader, raw[:19], basis, labels, 4)
        list(pipe.batches())
        np.testing.assert_array_equal(np.concatenate(complete), exact[:12])
        np.testing.assert_array_equal(pipe.fences[0].src, exact[16:19])
        np.testing.assert_array_equal(pipe.fences[1].src, exact[12:16])


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Build a complete report without running a training framework.
        pairs = []
        rates = {}
        for batch in (32, 128):
            rates[str(batch)] = {k: 40990.0 for k in t.ROUTES}
            steps = (4099 + batch - 1) // batch
            for i, seed in enumerate(range(7731, 7736)):
                runs = []
                for route in t.ROUTES[i:] + t.ROUTES[:i]:
                    epoch = dict(
                        wall_ms=100.0,
                        mean_step_ms=100.0 / steps,
                        next_ms=30,
                        last_batch_loss=0.2,
                        validation_loss=0.1,
                        updates=steps,
                    )
                    history = [dict(epoch, accuracy=a) for a in (0.5, 0.75, 0.875, 1)]
                    kernel = {str(batch): "vector", "3": "scalar"} if route == "axon" else None
                    runs.append(
                        dict(
                            route=route,
                            kernel=kernel,
                            history=history,
                            audit_sha256=f"{seed * 1000 + batch:064x}",
                            weights_sha256=f"{seed * 2000 + batch:064x}",
                            peak_allocated=8192,
                            first_step_ms=1,
                            pipeline_prepare_ms=1,
                            warm_ms=300,
                            samples_per_s=40990.0,
                            train_ms_to_target=300.0,
                        )
                    )
                pairs.append(
                    dict(
                        seed=seed,
                        batch=batch,
                        fixture_sha256=t.digest(*t.fixture(4099, seed)),
                        loader_first_pass_ms=2,
                        runs=runs,
                    )
                )
        cls.report = dict(
            scope="fixed_projection_for_pytorch_cuda_training",
            device="offline",
            torch="test",
            cuda="test",
            numpy="test",
            validation_target=0.8,
            arguments=dict(batches=[32, 128], seeds=5, workers=0, epochs=4, samples=4099),
            samples_per_s=rates,
            paired=pairs,
        )

    def test_summary_and_unreached_target(self):
        rows = verify.verify(self.report)
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r["paired_axon_over_route"] == 1 and r["target_hits"] == 5 for r in rows))
        report = deepcopy(self.report)
        for run in report["paired"][0]["runs"]:
            run["train_ms_to_target"] = None
            for epoch in run["history"]:
                epoch["accuracy"] = 0.5
        rows = verify.verify(report)
        self.assertTrue(
            all(r["target_hits"] == 4 and r["train_ms_to_target"] is None for r in rows[:5])
        )

    def test_paired_ratios(self):
        report = deepcopy(self.report)
        # Seed-wise medians for these two routes are equal, but three pairs
        # have faster CPU controls. The paired AXON speed factor is 0.5.
        for group, a, b in zip(report["paired"][:5], [4, 2, 1, 0.5, 0.25], [1, 0.5, 2, 4, 1]):
            for run in group["runs"]:
                scale = {"torch_cpu": a, "axon": b}.get(run["route"], 1)
                for e in run["history"][1:]:
                    e["wall_ms"] *= scale
                    e["mean_step_ms"] *= scale
                    e["next_ms"] *= scale
                run["warm_ms"] *= scale
                run["samples_per_s"] /= scale
                run["train_ms_to_target"] = 100 + 200 * scale
        row = verify.verify(report)[0]
        self.assertEqual((row["paired_axon_over_route"], row["axon_wins"]), (0.5, 2))

    def test_reject_protocol_drift(self):
        cases = [
            lambda r: r.pop("torch"),
            lambda r: r["arguments"].update(workers=False),
            lambda r: r["arguments"].update(samples=4099.0),
            lambda r: r["arguments"].update(seeds=1),
            lambda r: r["paired"].pop(),
            lambda r: r["paired"][0].update(seed=7732),
            lambda r: r["paired"][1].update(batch=128),
            lambda r: r["paired"][2]["runs"].reverse(),
            lambda r: r["paired"][0].update(fixture_sha256="f" * 64),
            lambda r: r["paired"][0]["runs"][2]["kernel"].pop("3"),
            lambda r: r["samples_per_s"]["32"].update(torch_gpu=2000),
            lambda r: r["samples_per_s"]["128"].pop("numpy"),
            lambda r: r["paired"][1]["runs"][1]["history"].pop(),
        ]
        for i, mutate in enumerate(cases):
            report = deepcopy(self.report)
            mutate(report)
            with self.subTest(case=i), self.assertRaises(ValueError):
                verify.verify(report)

    def test_reject_bad_evidence(self):
        for key, value in dict(
            audit_sha256="a" * 64,
            weights_sha256="x" * 64,
            warm_ms=290,
            train_ms_to_target=20,
            samples_per_s=float("inf"),
            first_step_ms=101,
            peak_allocated=True,
            pipeline_prepare_ms=-1,
            last_batch_loss=-1,
            validation_loss=float("nan"),
            updates=128,
            accuracy=1.1,
            wall_ms=0,
            mean_step_ms=True,
            next_ms=101,
        ).items():
            report = deepcopy(self.report)
            row = report["paired"][0]["runs"][0]
            (row if key in row else row["history"][0])[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.verify(report)


if __name__ == "__main__":
    unittest.main()
