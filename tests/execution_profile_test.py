"""Paired graph execution review, catalog, opt-in activation and rejection checks."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import execution_profile as tool
import profile_catalog
import axon_execution as runtime


def block(index, boot=0, run=0, calls=1000):
    key = dict(arch="x86_64", kernel_release="test", gpu="fixture", driver="100.0",
               hardware_key="c"*64, runtime_sha256="d"*64, math_sha256="e"*64,
               bindings_sha256="f"*64, environment_sha256="0"*64, layout_sha256="1"*64,
               allowed_cpus=[0], gpu_token="a"*64, polls=0, calls=calls, addresses="fixed",
               m=128, k=128, n=1, depth=2, bits=32, io="pinned_HH", path="direct")
    result = {}
    for mode, ns in zip(runtime.MODES, (1000, 940, 800, 700)):
        capture = mode == "replay" and calls > 1
        result[mode] = dict(runtime_ns=40, allocation_ns=30, plan_ns=60,
                            samples_ns=[ns]*calls, pinned_bytes=1024, device_bytes=65536, cpu_ns=1000,
                            h2d_bytes=512*calls, d2h_bytes=512*calls, captures=int(capture),
                            staged_calls=calls if mode == "staged" else 0,
                            chained_calls=1 if capture else calls if mode in ("chained", "replay") else 0,
                            replay_calls=calls-1 if capture else 0, verified=True)
    info = dict(schema="axon.execution-block.v1", key=key, order=list(runtime.MODES),
                processes=[tool.digest([index, boot, run, mode]) for mode in runtime.MODES],
                boot_token=tool.digest(boot), block=index, instrument_sha256="2"*64, results=result)
    info["fingerprint"] = tool.fingerprint(info)
    return info


def profile(boot=0, run=0, calls=1000, edit=None):
    blocks = [block(i, boot, run, calls) for i in range(6)]
    if edit:
        for b in blocks:
            edit(b)
            b["fingerprint"] = tool.fingerprint(b)
    return tool.pack(blocks[::-1], "fixture")


class ExecutionProfiles(unittest.TestCase):
    def test_paired_review_requires_both_comparisons(self):
        doc = profile()
        row = tool.check(doc)
        self.assertEqual(row["winner"], "replay")
        self.assertEqual(row["scores"]["replay"][0]["total_ns"], 700130)
        self.assertEqual(row["reasons"]["staged"], "insufficient_savings")

        def evaluation(edit):
            doc = profile(edit=edit)
            result = tool.check(doc)
            self.assertEqual(result["winner"], "chained")
            return result["reasons"]["replay"]
        def replay(b, ns):
            b["results"]["replay"]["samples_ns"] = [ns] * 1000
        self.assertEqual(evaluation(lambda b: replay(b, 730)), "insufficient_savings")
        self.assertEqual(evaluation(lambda b: replay(b, 1010) if b["block"] < 2 else None),
                         "too_few_wins")
        def change_tail(b):
            values = b["results"]["replay"]["samples_ns"]
            values[:11] = [841]*11
        self.assertEqual(evaluation(change_tail), "p99_regression")
        def miss(b):
            if b["block"] == 5:
                b["results"]["replay"]["samples_ns"][-1] = 1000001
        self.assertEqual(evaluation(miss), "more_misses")
        def rotate(b):
            b["key"]["addresses"] = "rotating"
            b["results"]["replay"].update(chained_calls=1000, replay_calls=0, captures=0)
        self.assertEqual(evaluation(rotate), "not_executed")

    def test_unverified_missing_duplicate_or_mixed(self):
        for edit in [
            lambda b: b["key"].pop("runtime_sha256"),
            lambda b: b["results"]["replay"].update(verified=1),
            lambda b: b["results"]["chained"].update(captures=1),
            lambda b: b["results"]["python"].update(h2d_bytes=0),
            lambda b: b["results"]["replay"].update(samples_ns=[True]*1000),
            lambda b: b["results"].pop("python"),
            lambda b: b.update(processes=["5"*64]*4),
            lambda b: b.update(order=["chained"]*4),
            lambda b: b["results"]["replay"].update(cpu_ns=0),
            lambda b: b.update(block=0),
            lambda b: b["key"].update(polls=b["block"]),
            lambda b: b["key"].update(uuid="not_public"),
        ]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                profile(edit=edit)
        with self.assertRaises(ValueError):
            tool.pack([block(0)], "fixture")

    def test_same_boot_reuse_and_shadow(self):
        policy = tool.review([profile()], local=True)
        key = policy["key"]
        token = policy["runs"][0]["boot_token"]
        opts = dict(mode="apply", boot_token=token)
        self.assertEqual(runtime.select(None, object())["reason"], "disabled")
        decision = runtime.select(key, policy, mode="shadow", boot_token=token)
        self.assertFalse(decision["applied"])
        self.assertEqual(decision["proposal"], "replay")
        self.assertTrue(runtime.select(key, policy, **opts)["applied"])
        self.assertEqual(runtime.select(key, policy, mode="apply")["reason"], "boot_mismatch")
        for field in runtime.LIMITS:
            res = runtime.select(key, policy, **opts, **{field: 1})
            self.assertEqual(res["reason"], "budget_" + field)
        for field in ("gpu_token", "environment_sha256", "bindings_sha256", "runtime_sha256",
                      "layout_sha256", "hardware_key"):
            result = runtime.select(dict(key, **{field:"b"*64}), policy, **opts)
            self.assertEqual(result["reason"], "key_mismatch")
        for field in ("calls", "m", "n", "polls"):
            result = runtime.select(dict(key, **{field:key[field]+1}), policy, **opts)
            self.assertEqual(result["reason"], "key_mismatch")
        for count in (1, 10, 100):
            short = tool.review([profile(calls=count)], local=True)
            self.assertEqual(runtime.select(short["key"], short, **opts)["reason"], "insufficient_samples")
        corrupted = copy.deepcopy(policy)
        corrupted["winner"] = "staged"
        corrupted["fingerprint"] = runtime.fingerprint(corrupted)
        self.assertEqual(runtime.select(key, corrupted, **opts)["reason"], "invalid_policy")

    def test_shared_requires_held_out_confirmation(self):
        docs = [profile(i) for i in range(3)]
        confirmation = profile(2, 1)
        with self.assertRaises(ValueError):
            tool.review(docs)
        with self.assertRaises(ValueError):
            tool.review(docs, confirmation=docs[0])
        with self.assertRaises(ValueError):
            tool.review(docs[:2]+[profile(1, 1)], confirmation=confirmation)
        policy = tool.review(docs, confirmation=confirmation)
        self.assertTrue(runtime.select(policy["key"], policy, mode="apply")["applied"])
        other = profile(2, 1, edit=lambda b: b["results"]["replay"].update(runtime_ns=1200000))
        policy = tool.review(docs, confirmation=other)
        self.assertIsNone(policy["winner"])

    def test_cli_and_catalog(self):
        cmd = [sys.executable, "-B", str(ROOT / "tools/execution_profile.py")]
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            sources = []
            for i in range(6):
                path = root / (str(i)+".json")
                path.write_text(json.dumps(block(i)))
                sources.append(str(path))
            packed = subprocess.check_output([*cmd, "pack", *sources, "--target", "fixture",
                                              "--root", str(root/"execution")], text=True).strip()
            (row,) = profile_catalog.catalog(root, kind="execution")
            self.assertEqual(row["runtime"]["calls"], 1000)
            self.assertNotIn("gpu_token", json.dumps(row))
            opts = [packed, "--local", "--policy", str(root/"decision.json")]
            for action in ("review", "verify"):
                subprocess.check_output([*cmd, action, *opts])
            doc = tool.load(Path(packed))
            doc["blocks"][0]["results"]["python"]["plan_ns"] += 10
            Path(packed).write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                profile_catalog.catalog(root, kind="execution")
            self.assertNotEqual(subprocess.run([*cmd, "verify", *opts], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
