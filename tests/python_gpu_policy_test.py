"""Synthetic decision gates are isolated from hardware observations."""
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import axon
import _axon_gpu as policy
import _axon_resident as resident


def fixture(key=None):
    key = key or ["transpose", 32, 64, 65, 64, 1000]
    def value(ns):
        return dict(total_ns=ns * 1000, prepare_ns=50, p50_ns=ns, p99_ns=ns+10, over_ms=0)
    case = dict(key=key, pairs=[[value(100), value(80)] for _ in range(6)],
                kernel=policy.KERNELS[key[0]], algorithm=0 if key[0] == "gemm" else -1, verified=True)
    if key[0] == "gemm":
        case.update(lt_version=120604, algorithm_info=dict(backend="cublaslt", algorithm=0, workspace_bytes=0))
    return policy.seal(dict(schema=policy.SCHEMA, identity={}, scope="local",
                            runs=[dict(boot="a"*64, trials=[dict(seed=i, cases=[copy.deepcopy(case)])
                                                            for i in (42, 43)])]))


def confirmed_fixture(*, reviewed=False):
    """Simulate independent boots with an exact source link for each public reload."""
    doc = fixture()
    doc["identity"] = dict(device_key="777")
    doc["scope"] = "reviewed" if reviewed else "local"
    doc["runs"] = [copy.deepcopy(doc["runs"][0]) for _ in range(3 if reviewed else 1)]
    libs = dict(cublas=[12, 6, 4], cublaslt=120604)
    for token, run in zip("abc", doc["runs"]):
        run["boot"] = token * 64
        for trial in run["trials"]:
            trial["libraries"] = dict(libs)
            pool = copy.deepcopy(trial["cases"][0])
            pool.update(key=["masked_pool", 32, 8, 512, 32, 1000],
                        kernel="masked_pool_fused_128", flags=32)
            gemm = fixture(["gemm", 32, 128, 128, 128, 1000])["runs"][0]["trials"][0]["cases"][0]
            gemm["flags"] = 4 | (2 << 8)
            info = {name: 0 for name in policy.LT_FIELDS}
            info.update(slot=2, config_key="42", lda=128, ldb=128, ldc=128, backend="cublaslt")
            gemm["algorithm_info"] = info
            trial["cases"].extend([pool, gemm])
        source = dict(schema=policy.SCHEMA, scope="local", identity=doc["identity"], runs=[run])
        reload = copy.deepcopy(run["trials"][0])
        reload.update(seed=44, mode="public_reload", source=policy.digest(source))
        run["trials"].append(reload)
    return policy.seal(doc)


class CompactPolicyTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "777.json"
        self.doc = confirmed_fixture()
        self.local = policy.compile_policy(self.doc)
        self.ctx = Mock()
        self.ctx.diagnostics.return_value = json.dumps(dict(cuda=self.doc["identity"]))
        self.x = np.zeros((64, 65), dtype="f")
        environment = patch.dict(os.environ, AXON_GPU_PROFILE_DIR=directory.name)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("AXON_GPU_PROFILE", None)
        for name, value in (("identity", self.doc["identity"]), ("boot", "a"*64),
                            ("libraries", self.local["libraries"])):
            mock = patch.object(policy, name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_compile_requires_confirmation_and_intersects_decisions(self):
        with self.assertRaises(ValueError):
            policy.compile_policy(fixture())
        self.assertEqual(self.local["source"], self.doc["fingerprint"])
        self.assertNotIn("runs", self.local)
        rules = policy.unpack_policy(json.loads(json.dumps(self.local)), True)
        self.assertEqual(rules, policy.inspect(self.doc, explicit=True))
        self.assertEqual(rules[("masked_pool", 32, 8, 512, 32, 1000)], 32)
        gemm = rules[("gemm", 32, 128, 128, 128, 1000)]
        self.assertEqual(gemm[:4], (0, 0, 120604, 516))
        self.assertTrue(policy.valid_digest(gemm[4]))
        doc = confirmed_fixture(reviewed=True)
        last = doc["runs"][-1]["trials"][-1]["cases"]
        last[1].update(flags=16, kernel="masked_pool_fused_64")
        last[2]["algorithm_info"]["tile"] = 99
        table = policy.compile_policy(policy.seal(doc))
        self.assertEqual(policy.unpack_policy(table, False), {("transpose", 32, 64, 65, 64, 1000): -1})

    def test_rejects_malformed_compact_tables(self):
        reviewed = policy.compile_policy(confirmed_fixture(reviewed=True))
        rule = [["transpose", 32, 64, 65, 64, 1000], -1]
        bad = [dict(revision=policy.REVIEW_REVISION+1), dict(revision=True), dict(revision=1.0),
               dict(precision="tf32"), dict(layout="host"),
               dict(source="bad"), dict(boots=["a"*64]*3), dict(boots=reviewed["boots"][:2]),
               dict(rules=[rule, rule]), dict(rules=[[rule[0][:-1]+[999], -1]]),
               dict(rules=[[rule[0], 32]]), dict(rules=[[["masked_pool", 32, 8, 512, 32, 1000], 48]]),
               dict(rules=[[["gemm", 32, 128, 128, 128, 1000], [0, 0, 120604, 4, "invalid"]]])]
        for change in bad:
            with self.subTest(change=change):
                doc = policy.seal({**reviewed, **change})
                with self.assertRaises(ValueError):
                    policy.unpack_policy(doc, False)
                self.path.write_text(json.dumps(doc))
                self.assertEqual(policy.load(self.path, self.ctx, False), ({}, "invalid"))
                with self.assertRaises(ValueError):
                    policy.load(self.path, self.ctx, True)
        reviewed["rules"] = []
        self.path.write_text(json.dumps(reviewed))
        self.assertEqual(policy.load(self.path, self.ctx, False), ({}, "invalid"))

    def test_cache_revalidates_context_boot_and_libraries(self):
        self.path.write_text(json.dumps(self.local))
        policy._compact.cache_clear()
        self.addCleanup(policy._compact.cache_clear)
        with patch.object(policy, "unpack_policy", wraps=policy.unpack_policy) as unpack:
            rules, scope = policy.load(self.path, self.ctx, True)
            self.assertEqual(scope, "local")
            self.assertEqual(policy.load(self.path, self.ctx, True), (rules, scope))
            self.assertEqual(unpack.call_count, 1)
            for field, value, reason in (("identity", {"device_key": "778"}, "device_mismatch"),
                                         ("boot", "b"*64, "boot_mismatch"),
                                         ("libraries", {}, "library_mismatch")):
                with patch.object(policy, field, return_value=value):
                    self.assertEqual(policy.load(self.path, self.ctx, True), ({}, reason))
            self.assertEqual(unpack.call_count, 1)
        self.assertEqual(policy.load(self.path, self.ctx, False), ({}, "invalid"))

    def test_exact_batch_namespace(self):
        fields = dict(m=128, k=32, n=128, batch=64, slots=2, mode="submit", ownership="snapshot",
                      visibility="wait", weight="fixed", layout="packed", calls=10,
                      budget=32 << 20, pinned_budget=16 << 20)
        original = policy.batch_key(**fields)
        self.assertTrue(policy.valid_digest(original))
        for key, value in fields.items():
            other = 1 if key == "slots" else value + 1 if type(value) is int else value + "-different"
            self.assertNotEqual(policy.batch_key(**{**fields, key: other}), original)
        with self.assertRaises(ValueError):
            policy.batch_key(**{**fields, "pinned_budget": -1})

    def test_lazy_directory_lookup_and_replacement(self):
        reviewed = policy.compile_policy(confirmed_fixture(reviewed=True))
        (self.directory / "778.json").write_text(json.dumps(reviewed))
        rt = axon.Runtime()
        self.assertEqual(rt.gpu_profile_status, "pending")
        self.assertFalse(rt._devices)
        self.ctx.diagnostics.assert_not_called()
        def lookup(calls):
            return policy.select(rt, self.ctx, "transpose", self.x, 64, calls)
        self.assertEqual(lookup(1000), (0, -1))
        self.assertEqual(rt.gpu_profile_status, "missing")
        self.path.write_text(json.dumps(reviewed))
        rt.clear_cache()
        self.assertEqual(rt.gpu_profile_status, "pending")
        # A hand-copied table is usable for explicit diagnostics only.
        self.assertEqual(lookup(1000), (0, -1))
        self.assertEqual(rt.gpu_profile_status, "invalid")
        with patch.dict(os.environ, AXON_GPU_PROFILE=str(self.path)):
            self.assertEqual(policy.select(axon.Runtime(), self.ctx, "transpose", self.x, 64, 1000), (0,-1))
        rt = axon.Runtime(gpu_profile=self.path)
        with patch.object(policy, "boot", return_value="d"*64):
            self.assertEqual(lookup(1000), (2, -1))
        self.assertEqual(rt.gpu_profile_status, "reviewed")
        self.assertEqual(lookup(999), (0, -1))
        self.assertEqual(lookup(1001), (0, -1))
        rt = axon.Runtime()
        self.path.write_text(json.dumps(self.local))
        rt.clear_cache()
        self.assertEqual(lookup(1000), (0, -1))
        self.assertEqual(rt.gpu_profile_status, "invalid")
        self.assertFalse(rt._devices)

    def test_path_precedence_and_opt_in(self):
        self.path.write_text(json.dumps(policy.compile_policy(confirmed_fixture(reviewed=True))))
        path = self.directory / "local.json"
        path.write_text(json.dumps(self.local))
        def lookup(rt):
            return policy.select(rt, self.ctx, "transpose", self.x, 64, 1000)[0]
        with patch.dict(os.environ, AXON_GPU_PROFILE=str(path)):
            rt = axon.Runtime()
            self.assertEqual(lookup(rt), 0)
            self.assertEqual(rt.gpu_profile_status, "invalid")
            self.assertEqual(lookup(axon.Runtime(gpu_profile=path)), 2)
        self.ctx.diagnostics.assert_not_called()
        for kwargs in (dict(realtime=True), dict(profile="off"), dict(deadline_us=700)):
            self.assertEqual(lookup(axon.Runtime(**kwargs)), 0)
        self.ctx.diagnostics.assert_not_called()

    def test_product_falls_back_once_for_workspace_oom(self):
        self.path.write_text(json.dumps(self.local))
        rt = axon.Runtime(gpu_profile=self.path)
        a, b, out = [np.empty((128, 128), dtype="f") for _ in range(3)]
        baseline = Mock()
        with patch.object(rt, "_device", return_value=self.ctx):
            for error in (RuntimeError("cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY"),
                          RuntimeError("cuMemAlloc: out of memory"), MemoryError()):
                with self.subTest(error=error):
                    self.ctx.prepare_matmul.reset_mock()
                    self.ctx.prepare_matmul.side_effect = [error, baseline]
                    plan = resident.product(rt, a, b, out, 1000)
                    self.assertIs(plan, baseline)
                    self.assertEqual(self.ctx.prepare_matmul.call_args_list, [
                        call(a, b, out=out, _flags=516), call(a, b, out=out)])
                    self.assertEqual(rt.last_selection["reason"], "workspace_fallback")
                    self.assertEqual(rt.last_selection["kernel"], "cublas")
            self.ctx.prepare_matmul.reset_mock()
            self.ctx.prepare_matmul.side_effect = [MemoryError(), RuntimeError("baseline failure")]
            with self.assertRaisesRegex(RuntimeError, "baseline failure"):
                resident.product(rt, a, b, out, 1000)
            self.assertEqual(self.ctx.prepare_matmul.call_count, 2)
        baseline.execute.assert_not_called()

    def test_product_propagates_unrelated_errors(self):
        self.path.write_text(json.dumps(self.local))
        rt = axon.Runtime(gpu_profile=self.path)
        a, b, out = [np.empty((128, 128), dtype="f") for _ in range(3)]
        with patch.object(rt, "_device", return_value=self.ctx):
            for message in ("cuMemAlloc: CUDA_ERROR_INVALID_VALUE", "cuLaunchKernel: CUDA_ERROR_OUT_OF_MEMORY"):
                with self.subTest(message=message):
                    self.ctx.prepare_matmul.reset_mock()
                    self.ctx.prepare_matmul.side_effect = RuntimeError(message)
                    with self.assertRaisesRegex(RuntimeError, message):
                        resident.product(rt, a, b, out, 1000)
                    self.ctx.prepare_matmul.assert_called_once_with(a, b, out=out, _flags=516)


class DecisionTests(unittest.TestCase):
    def test_lt_version_and_workspace(self):
        key = ("gemm", 32, 128, 128, 128, 1000)
        doc = fixture(list(key))
        with TemporaryDirectory() as d:
            path = Path(d) / "lt.json"
            path.write_text(json.dumps(doc))
            with patch.object(policy, "identity", return_value={}), patch.object(policy, "boot", return_value="a"*64):
                with patch.object(policy, "lt_version", return_value=120604):
                    self.assertEqual(policy.load(path, None, True)[0][key], (0, 0, 120604))
                with patch.object(policy, "lt_version", return_value=120605):
                    self.assertFalse(policy.load(path, None, True)[0])
        doc["runs"][0]["trials"][0]["cases"][0]["algorithm_info"]["workspace_bytes"] = 1024
        self.assertFalse(policy.inspect(policy.seal(doc), explicit=True))

    def test_gates_on_each_seed(self):
        doc = fixture()
        self.assertEqual(len(policy.inspect(doc, explicit=True)), 1)
        for field, value in (("p99_ns", 116), ("over_ms", 1), ("total_ns", 90001)):
            test = copy.deepcopy(doc)
            for pair in test["runs"][0]["trials"][1]["cases"][0]["pairs"]:
                pair[1][field] = value
            self.assertFalse(policy.inspect(policy.seal(test), explicit=True))
        for bad in (1, 2):
            test = copy.deepcopy(doc)
            for pair in test["runs"][0]["trials"][1]["cases"][0]["pairs"][:bad]:
                pair[1]["total_ns"] = 100001
            self.assertEqual(bool(policy.inspect(policy.seal(test), explicit=True)), bad == 1)
        for field, value in (("verified", False), ("kernel", "unsupported")):
            test = copy.deepcopy(doc)
            test["runs"][0]["trials"][0]["cases"][0][field] = value
            self.assertFalse(policy.inspect(policy.seal(test), explicit=True))

    def test_scope_integrity_and_independent_boot(self):
        doc = fixture()
        with self.assertRaises(ValueError):
            policy.inspect(doc, explicit=False)
        doc["identity"]["driver"] = "changed"
        with self.assertRaises(ValueError):
            policy.inspect(doc, explicit=True)
        doc["scope"] = "reviewed"
        doc["runs"] = [copy.deepcopy(doc["runs"][0]) for _ in range(3)]
        with self.assertRaises(ValueError):
            policy.inspect(policy.seal(doc), explicit=False)
        for i, run in enumerate(doc["runs"]):
            run["boot"] = str(i)*64
        with self.assertRaises(ValueError):
            policy.inspect(policy.seal(doc), explicit=False)
        for run in doc["runs"]:
            source = dict(schema=policy.SCHEMA, scope="local", identity=doc["identity"], runs=[run])
            check = copy.deepcopy(run["trials"][0])
            check.update(seed=44, mode="public_reload", source=policy.digest(source),
                         libraries=dict(cublas=[12, 6, 4], cublaslt=120604))
            run["trials"].append(check)
        self.assertEqual(len(policy.inspect(policy.seal(doc), explicit=False)), 1)
        broken = copy.deepcopy(doc)
        broken["runs"][0]["trials"][2]["source"] = "a"*64
        with self.assertRaises(ValueError):
            policy.inspect(policy.seal(broken), explicit=False)
        doc["runs"][0]["trials"][0]["seed"] = 43
        with self.assertRaises(ValueError):
            policy.inspect(policy.seal(doc), explicit=False)

    def test_layout_calls_and_identity(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "gpu.json"
            path.write_text(json.dumps(fixture()))
            with patch.object(policy, "identity", return_value={}), patch.object(policy, "boot", return_value="a"*64):
                rt = axon.Runtime(gpu_profile=path)
                a = np.zeros((64, 65), "f")
                self.assertEqual(policy.select(rt, None, "transpose", a, 64, 1000)[0], 2)
                for x, width, calls in ((a, 64, 1), (a.T, 65, 1000), (a.astype("d"), 64, 1000)):
                    self.assertEqual(policy.select(rt, None, "transpose", x, width, calls)[0], 0)
                self.assertEqual(policy.load(path, None, False)[1], "invalid")
                rt.clear_cache()
                self.assertEqual(rt.gpu_profile_status, "pending")
                self.assertIsNone(rt._gpu_rules)
            with patch.object(policy, "identity", return_value={"other": 1}):
                self.assertEqual(policy.load(path, None, True)[1], "device_mismatch")
            with patch.object(policy, "identity", return_value={}), patch.object(policy, "boot", return_value="b"*64):
                self.assertEqual(policy.load(path, None, True)[1], "boot_mismatch")
            path.write_text("broken")
            with self.assertRaises(ValueError):
                policy.load(path, None, True)
            self.assertEqual(policy.load(path, None, False)[0], {})
            with patch.dict(os.environ, AXON_GPU_PROFILE=str(path)):
                self.assertEqual(axon.Runtime(profile="off").gpu_profile_status, "disabled")
                self.assertEqual(axon.Runtime(realtime=True).gpu_profile_status, "disabled")
                rt = axon.Runtime()
                self.assertEqual(rt.gpu_profile_status, "pending")
                self.assertFalse(rt._devices)

    def test_invalid_input_does_not_probe_device(self):
        for options in (dict(profile="off"), dict(deadline_us=70), dict(realtime=True)):
            with self.assertRaises(ValueError):
                axon.Runtime(gpu_profile="profile.json", **options)
        rt = axon.Runtime()
        with self.assertRaises(TypeError):
            rt.prepare_transpose(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            rt.prepare_masked_pool(None, None, None, expected_calls=False)
        self.assertFalse(rt._devices)


@unittest.skipUnless(os.environ.get("AXON_TEST_CUDA") == "1" and os.environ.get("AXON_TEST_CUDA_OPS") != "0",
                     "requires CUDA row operators")
class DeviceTests(unittest.TestCase):
    def test_lt_choice_and_rebind(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "profile.json"
            rt = axon.Runtime(gpu_profile=path)
            ctx = rt.cuda
            eye = np.eye(128, dtype=np.float32)
            a, b = ctx.upload(eye), ctx.upload(eye)
            out = ctx.empty(eye.shape, eye.dtype)
            candidate = ctx.prepare_matmul(a, b, out=out, _flags=policy.FLAGS["gemm"])
            info = json.loads(candidate.diagnostics())["gemm"]
            del candidate
            if info["backend"] != "cublaslt" or not policy.lt_version():
                self.skipTest("no supported cuBLASLt candidate")
            doc = fixture(["gemm", 32, 128, 128, 128, 1000])
            doc["identity"] = policy.identity(ctx)
            doc["runs"][0]["boot"] = policy.boot()
            for change in (0, 10000):
                for trial in doc["runs"][0]["trials"]:
                    choice = dict(info, algorithm=info["algorithm"] + change)
                    trial["cases"][0].update(lt_version=policy.lt_version(), algorithm=choice["algorithm"],
                                             algorithm_info=choice)
                path.write_text(json.dumps(policy.seal(doc)))
                rt.clear_cache()
                plan = rt.prepare_matmul(a, b, out=out, expected_calls=1000)
                self.assertEqual(rt.last_selection["reason"], "algorithm_changed" if change else "gpu_profile")
                np.testing.assert_array_equal(plan.execute().to_host(), eye)
                del plan

    def test_rows_in_place_updates_and_context(self):
        rt = axon.Runtime()
        ctx = rt.cuda
        x = np.arange(64 * 65, dtype="f").reshape(64, 65)
        device = ctx.upload(x)
        plan = rt.prepare_transpose(device)
        self.assertEqual(rt.last_selection["kernel"], "transpose")
        np.testing.assert_array_equal(plan.execute().to_host(), x.T)
        device.copy_from(-x)
        np.testing.assert_array_equal(plan.execute().to_host(), -x.T)
        with self.assertRaises(ValueError):
            rt.prepare_transpose(device, out=device)
        with self.assertRaises(ValueError):
            axon.Runtime().prepare_transpose(device)
        with self.assertRaises((ValueError, RuntimeError)):
            ctx._prepare_row("transpose", device, _flags=8)
        mask = np.ones_like(x)
        mask[0] = 0
        scores = ctx.upload(np.zeros_like(x))
        values = np.arange(x.size * 2, dtype="f").reshape(-1, 2)
        values[:65] = np.nan
        pool = rt.prepare_masked_pool(scores, ctx.upload(mask), ctx.upload(values))
        expected = values.reshape(64, 65, 2).mean(axis=1)
        expected[0] = 0
        np.testing.assert_allclose(pool.execute().to_host(), expected, rtol=1e-5)

    def test_local_rule_is_scoped_to_one_plan(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "profile.json"
            rt = axon.Runtime(gpu_profile=path)
            ctx = rt.cuda
            doc = fixture()
            doc["identity"] = policy.identity(ctx)
            doc["runs"][0]["boot"] = policy.boot()
            path.write_text(json.dumps(policy.seal(doc)))
            x = np.arange(64*65, dtype=np.float32).reshape(64, 65)
            a = ctx.upload(x)
            plan = rt.prepare_transpose(a, expected_calls=1000)
            self.assertEqual(rt.last_selection["kernel"], "transpose_tiled")
            self.assertEqual(rt.gpu_profile_status, "local")
            base = rt.prepare_transpose(a, expected_calls=999)
            self.assertEqual(rt.last_selection["kernel"], "transpose")
            np.testing.assert_array_equal(plan.execute().to_host(), x.T)
            np.testing.assert_array_equal(base.execute().to_host(), x.T)
            self.assertEqual(json.loads(plan.diagnostics())["operator_kernels"], ["transpose_tiled"])


if __name__ == "__main__":
    unittest.main()
