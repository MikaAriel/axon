#!/usr/bin/env python3
"""Validate a policy against its source and exercise it with changing NumPy arrays."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmark_python import THREAD_KEYS, fingerprint, inputs
from python_profile import load, require, review


def exercise(policy_path, doc, index):
    import axon
    import numpy as np

    policy = load(policy_path)
    rt = axon.Runtime(profile=policy_path)
    require(rt.profile_status == policy["scope"], "profile not loaded: " + rt.profile_status)
    rule = policy["rules"][index]
    layout = rule["layout"]
    spec = doc["measurements"]["python-f" + str(layout["precision"])]
    require(layout == spec["layout"] and spec["batch"] <= 4096 and
            spec["batch"] * spec["rows"] * (spec["k"] + spec["cols"]) +
            spec["k"] * spec["cols"] <= 16_777_216, "invalid or excessive replay layout")
    stack, b, outputs, ref = inputs(np, argparse.Namespace(**spec))
    a, out, expected = stack[0], outputs[0], ref[0]
    rows = []
    for phase in ("cold", "warm"):
        if phase == "warm":
            # A direct call need not initialize the runtime. Warm it explicitly.
            axon.prepare_matmul(a, b, out=out, provider="axon").execute()
        count = rule["counts"][-1]
        threshold = rule[phase + "_calls"]
        method = "prepared" if threshold is not None and count >= threshold else "direct"
        plan = rt.prepare_matmul(a, b, out=out, expected_calls=count)
        selection = rt.last_selection
        require(selection["reason"] == "profile_" + phase and plan.method == method and
                plan.provider == (rule["provider"] if method == "prepared" else "axon")
                and plan.device == "cpu", "policy selection mismatch")
        for value in (1, -2, 3):
            a[0, 0] = value
            expected[0] = np.einsum("k,kn->n", a[0], b, dtype=np.float64)
            out.fill(np.nan)
            require(plan.execute() is out, "output replacement")
            np.testing.assert_array_equal(out, expected)
        rows.append(dict(reason=selection["reason"], expected_calls=count, method=method,
                         provider=plan.provider, kernel=plan.kernel, verified_outputs=3))
    rt.prepare_matmul(a, b, out=out, expected_calls=count + 1)
    require(not rt.last_selection["reason"].startswith("profile_"), "out-of-range policy applied")
    rt.prepare_matmul(a, b, out=out, expected_calls=count, provider="axon")
    require(not rt.last_selection["reason"].startswith("profile_"), "explicit choice overridden")
    return dict(precision=spec["precision"], cases=rows, range_checked=True, explicit_checked=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--rule", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    docs = [load(p) for p in args.files]
    policy = review(docs, local=args.local)
    require(policy == load(args.policy), "policy differs from reviewed measurements")
    if args.rule is not None:
        print(json.dumps(exercise(args.policy, docs[0], args.rule)))
        return
    rows = [json.loads(subprocess.check_output(
        [sys.executable, "-B", __file__, *sys.argv[1:], "--rule", str(i)]))
            for i in range(len(policy["rules"]))]
    result = dict(schema="axon.python-replay.v1", target=policy["target"], scope=policy["scope"],
                  policy_sha256=policy["fingerprint"], sources=policy["evidence"], rules=rows)
    result["fingerprint"] = fingerprint(result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
