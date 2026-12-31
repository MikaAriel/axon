"""CPU-only validation of TensorRT benchmark accounting and failure paths."""

import copy
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from trt_pair_build import digest, idle, validate
from trt_pair_run import measured_child, validate_plan
from trt_pair_verify import verify


def example():
    rec = dict(
        case="mlp",
        tf32=False,
        aux_streams=0,
        tensorrt="10.13.3.9",
        workspace_limit_bytes=128 << 20,
        plan_bytes=1,
        build_ns=100,
        plan_sha256="a" * 64,
        files={k: "b" * 64 for k in ("x.f32", "y.f32", "model.onnx")},
    )

    def report(name, p50):
        return dict(
            route=name,
            scope="pinned_to_fp64_sum",
            prepare_ns=123,
            first_ns=200,
            p50_ns=p50,
            p95_ns=150,
            p99_ns=180,
            p999_ns=212,
            max_ns=220,
            samples=32,
            verified_calls=33,
            h2d_bytes=768,
            d2h_bytes=768,
            checksum=1.0,
            max_abs_error=0.0,
            process_peak_rss_kib=300,
        )

    paired = [
        dict(
            type="pair",
            case="mlp",
            index=i,
            receipt=copy.deepcopy(rec),
            repeats=32,
            warmup=0,
            order=["direct", "axon"][:: -1 if i % 2 else 1],
            results=dict(direct=report("direct", 100), axon=report("axon", 50)),
        )
        for i in range(10)
    ]
    paired.append(
        dict(
            type="summary",
            case="mlp",
            pairs=10,
            comparisons=dict(direct_over_axon=dict(median_speedup=2, p50_wins=10, p99_regressions=0)),
        )
    )
    return paired


class Comparison(unittest.TestCase):
    def test_monitored_worker(self):
        with patch("metal.monitor", side_effect=lambda proc, t: proc.wait(timeout=3)):
            result = measured_child([sys.executable, "-B", "-c", "print(17)"])
            self.assertEqual(result, 17)
        with patch("metal.monitor", side_effect=RuntimeError("device taken")) as guard:
            with self.assertRaisesRegex(RuntimeError, "device taken"):
                measured_child([sys.executable, "-B", "-c", "import time;time.sleep(60)"])
            self.assertIsNotNone(guard.call_args.args[0].poll())

    def test_pairs(self):
        result = verify(map(json.dumps, example()))[0]
        self.assertEqual(result["pair_bootstrap_95"]["direct_over_axon"], [2, 2])

    def test_ten_native_pairs(self):
        # The main series has no Python, segmented or resident rows.
        for case, h2d, d2h in [("mlp", 768, 768), ("resnet18-b1", 602112, 4000)]:
            rows = example()
            rows[-1]["case"] = case
            for pair in rows[:-1]:
                pair.update(case=case, warmup=100, repeats=2000)
                pair["receipt"]["case"] = case
                for result in pair["results"].values():
                    result.update(samples=2000, verified_calls=2101, h2d_bytes=h2d, d2h_bytes=d2h)
            result = verify(map(json.dumps, rows), paired=True)[0]
            self.assertEqual(set(result["process_medians"]), {"direct", "axon"})
            self.assertEqual(result["pair_bootstrap_95"]["direct_over_axon"], [2, 2])
            rows.pop(-2)
            rows[-1]["pairs"] = 9
            rows[-1]["comparisons"]["direct_over_axon"]["p50_wins"] = 9
            with self.assertRaisesRegex(RuntimeError, "ten direct"):
                verify(map(json.dumps, rows), paired=True)
        with self.assertRaisesRegex(RuntimeError, "ten direct"):
            verify(map(json.dumps, example()), paired=True)

    def test_invalid_receipt_types(self):
        for mutate in [
            lambda r: r[1].update(index=True),
            lambda r: r[1]["receipt"].update(aux_streams=False),
            lambda r: r[-1]["comparisons"]["direct_over_axon"].update(p99_regressions=False),
            lambda r: r[1]["results"]["direct"].update(max_abs_error=False),
            lambda r: r[2]["results"]["axon"].update(checksum=True),
        ]:
            rows = example()
            mutate(rows)
            with self.assertRaises(RuntimeError):
                verify(map(json.dumps, rows))
        for version in ["10.13.31", "10.13.3.invalid"]:
            rows = example()
            for trial in rows[:-1]:
                trial["receipt"]["tensorrt"] = version
            with self.assertRaisesRegex(RuntimeError, "invalid plan settings"):
                verify(map(json.dumps, rows))

    def test_bad_report(self):
        for field, bad in [
            ("h2d_bytes", 0),
            ("d2h_bytes", 16),
            ("checksum", 1.1),
            ("checksum", float("nan")),
            ("verified_calls", 32),
            ("samples", 1),
            ("p50_ns", 200),
            ("max_ns", 0),
            ("scope", "resident_run_and_sync"),
            ("max_abs_error", -1),
        ]:
            rows = example()
            rows[2]["results"]["direct"][field] = bad
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                verify(map(json.dumps, rows))

    def test_mixed_or_missing_trials(self):
        for mutation in [
            lambda rows: rows.pop(),
            lambda rows: rows.pop(1),
            lambda rows: rows[1]["order"].reverse(),
            lambda rows: rows[0]["results"].pop("axon"),
            lambda rows: rows[3]["receipt"].update(tf32=True),
            lambda rows: rows[2]["receipt"].update(plan_sha256="c" * 64),
            lambda rows: rows[-1].update(comparisons={}),
            lambda rows: rows.extend(example()),
        ]:
            rows = example()
            mutation(rows)
            with self.assertRaises(RuntimeError):
                verify(map(json.dumps, rows))

    def test_hash_binding(self):
        with TemporaryDirectory() as base:
            root = Path(base)
            bank = root / "mlp"
            bank.mkdir()
            files = {}
            for name in ("x.f32", "y.f32", "model.onnx"):
                (bank / name).write_bytes(bytes(4096))
                files[name] = digest(bank / name)
            meta = dict(case="mlp", batch=6, inputs=32, outputs=32, rows=32, files=files)
            (bank / "fixture.json").write_text(json.dumps(meta))
            plan = root / "mlp.plan"
            plan.write_bytes(b"abc")
            (root / "mlp.json").write_text(
                json.dumps(
                    dict(
                        case="mlp",
                        files=files,
                        plan_sha256=digest(plan),
                        plan_bytes=3,
                        tf32=False,
                        aux_streams=0,
                    )
                )
            )
            self.assertEqual(validate_plan(root, root, "mlp")["plan_bytes"], 3)
            plan.write_bytes(b"def")
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                validate_plan(root, root, "mlp")
            (bank / "x.f32").write_bytes(b"a" * 4096)
            with self.assertRaisesRegex(RuntimeError, "fixture changed"):
                validate(root, "mlp")

    def test_preflight_charges_delayed_usage_but_rejects_processes(self):
        # The underlying probe handles utilization decay. An occupied
        # process or unknown display is terminal even on the later probes.
        with patch("time.sleep") as nap:
            import sys

            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
            with patch("inference_warp.idle") as probe:
                idle()
                self.assertEqual(probe.call_count, 3)
                self.assertEqual(nap.call_count, 2)
            with patch("inference_warp.idle", side_effect=[None, RuntimeError("occupied")]) as probe:
                with self.assertRaisesRegex(RuntimeError, "occupied"):
                    idle()
                self.assertEqual(probe.call_count, 2)

    def test_no_device_authorization(self):
        with (
            patch.dict(os.environ, {"AXON_TEST_CUDA": "", "CUDA_VISIBLE_DEVICES": ""}),
            patch("time.sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "opt-in"):
                idle()


if __name__ == "__main__":
    unittest.main()
