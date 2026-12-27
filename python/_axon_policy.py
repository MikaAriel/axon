"""Startup-only selection policy. The execution object is always an AXON native plan."""
import hashlib
import json
import os
from pathlib import Path
import re

from _axon_environment import get_boot_token, get_environment, provider_identity

SCHEMA = "axon.python-policy.v1"
PROVIDERS = ("axon", "openblas", "onemkl")


def digest(doc):
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_policy(policy, *, allow_local=False):
    """Check an exported decision table. The offline reviewer also replays the raw evidence."""
    require(policy["schema"] == SCHEMA and policy["fingerprint"] ==
            digest({k: v for k, v in policy.items() if k != "fingerprint"}), "invalid Python policy")
    local = policy["scope"] == "local"
    require((local and allow_local) or policy["scope"] == "reviewed", "explicit local policy required")
    evidence = policy["evidence"]
    require(len(evidence) == 1 if local else len(evidence) >= 3,
            "insufficient evidence")
    for key in ("boot_token", "fingerprint"):
        ids = {item[key] for item in evidence}
        require(len(ids) == len(evidence) and all(re.fullmatch("[0-9a-f]{64}", s) for s in ids),
                "independent measurements required")
    conditions = policy["conditions"]
    require(conditions["blas_inspected"] is True and conditions["blas"] and
            all(b["num_threads"] == 1 and b["version"] for b in conditions["blas"]),
            "BLAS thread settings unverified")
    require(all(conditions[k] for k in ("hardware_key", "math_build_id", "runtime_build_id",
                                        "extension_sha256", "arch", "kernel_release", "allowed_cpus",
                                        "python_minor", "soabi", "numpy")), "incomplete runtime identity")
    seen = set()
    for rule in policy["rules"]:
        layout = digest(rule["layout"])
        require(layout not in seen and rule["provider"] in PROVIDERS and rule["kernel"],
                "duplicate layout or invalid provider")
        seen.add(layout)
        if rule["provider"] != "axon":
            vendor = rule["provider_identity"]
            require(vendor["provider"] == rule["provider"] and vendor["version"] and
                    all(re.fullmatch("[0-9a-f]{64}", vendor[k]) for k in ("path_sha256", "library_sha256")),
                    "missing provider binary identity")
        counts = rule["counts"]
        require(len(counts) >= 2 and counts == sorted(set(counts)) and counts[0] == 1
                and all(type(v) is int and 1 <= v <= 65536 for v in counts), "invalid call counts")
        for key in ("cold_calls", "warm_calls"):
            v = rule[key]
            require(v is None or (type(v) is int and v in counts), "unsupported threshold")
    require(seen, "empty policy")


def _layout(a, b, out):
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        return None
    def offset(array):
        return array.__array_interface__["data"][0] % 64
    return dict(rows=a.shape[0], k=a.shape[1], cols=b.shape[1], precision=a.itemsize * 8,
                lda=a.strides[0] // a.itemsize, ldb=b.strides[0] // b.itemsize,
                ldout=out.strides[0] // out.itemsize, b_ndim=2, a_mod64=offset(a),
                b_mod64=offset(b), out_mod64=offset(out))


class Runtime:
    """Load an optional matching policy once. Never change global thread counts or affinity."""

    def __init__(self, profile="auto", *, pool=None, device="cpu", realtime=False):
        import axon
        require(device in ("cpu", "cuda", "auto"), "unknown device")
        require(not realtime or device == "cpu", "realtime preparation requires CPU")
        if pool is not None and not isinstance(pool, axon.BufferPool):
            raise TypeError("pool must be an axon.BufferPool")
        self.pool = pool
        self.device = device
        self.realtime = realtime
        self._policy = None
        self.profile_status = "disabled"
        if profile is None or profile == "off" or realtime:
            return
        automatic = profile == "auto"
        if automatic:
            path = os.environ.get("AXON_PYTHON_PROFILE")
            if not path:
                path = Path(__file__).with_name("axon-python-policy.json")
                if not path.is_file():
                    self.profile_status = "no_profile"
                    return
        else:
            path = profile
        import numpy as np
        policy = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            check_policy(policy, allow_local=not automatic)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("malformed Python policy") from exc
        if policy["scope"] == "local" and policy["evidence"][0]["boot_token"] != get_boot_token():
            self.profile_status = "boot_mismatch"
        elif policy["conditions"] != get_environment(axon, np):
            self.profile_status = "environment_mismatch"
        else:
            self._policy = policy
            self.profile_status = policy["scope"]

    @property
    def hints(self):
        """Shape-specific measurements for application scheduling. No implicit worker creation."""
        import copy
        return copy.deepcopy(self._policy["hints"]) if self._policy else {}

    def _match(self, a, b, out):
        if self._policy is None:
            return None
        # The build and BLAS snapshot belongs to this Runtime. Check the calling
        # thread's affinity separately, without hashing the extension per product.
        if sorted(os.sched_getaffinity(0)) != self._policy["conditions"]["allowed_cpus"]:
            return None
        layout = _layout(a, b, out)
        return next((r for r in self._policy["rules"] if r["layout"] == layout), None)

    def prepare_matmul(self, a, b, out=None, *, expected_calls=1, provider=None,
                       method="auto", device=None):
        """Bind once. Explicit choices take priority over matching CPU measurements."""
        import axon
        import numpy as np
        import sys
        require(type(expected_calls) is int and 0 < expected_calls <= sys.maxsize,
                "expected_calls must be a positive integer")
        require(method in ("auto", "prepared", "direct"), "invalid method")
        target = self.device if device is None else device
        require(target in ("cpu", "auto", "cuda"), "invalid device")
        if self.realtime:
            require(target == "cpu" and provider in (None, "axon") and method != "direct",
                    "realtime preparation requires a fixed AXON CPU plan")
            require(out is not None or self.pool is not None, "supply a reusable output or a fixed pool")
            method, provider = "prepared", "axon"
        if type(a) is not np.ndarray or type(b) is not np.ndarray:
            raise TypeError("expected plain NumPy arrays")
        if a.dtype not in (np.float32, np.float64) or b.dtype != a.dtype:
            raise TypeError("expected matching native float32 or float64 inputs")
        if out is None and (self.pool is not None or self._policy is not None):
            require(a.ndim in (2, 3) and 1 <= b.ndim <= a.ndim and a.shape[-1] == b.shape[-2 if b.ndim > 1 else 0]
                    and (b.ndim < 3 or a.shape[0] == b.shape[0]), "incompatible matrix dimensions")
            shape = a.shape[:-1] + (() if b.ndim == 1 else (b.shape[-1],))
            out = (self.pool.empty if self.pool is not None else np.empty)(shape, dtype=a.dtype)
        if out is not None and (type(out) is not np.ndarray or out.dtype != a.dtype):
            raise TypeError("expected a NumPy output array with matching dtype")
        if target != "cpu":
            require(method != "direct" and provider in (None, "auto"), "conflicting CPU and device options")
            return axon.prepare_matmul(a, b, out, device=target, expected_calls=expected_calls)
        selected = None
        if method == "auto":
            rule = self._match(a, b, out) if provider is None else None
            if rule and expected_calls <= rule["counts"][-1]:
                threshold = rule["warm_calls" if axon._runtime_ready() else "cold_calls"]
                method = "prepared" if threshold is not None and expected_calls >= threshold else "direct"
                provider = rule["provider"] if method == "prepared" else "axon"
                if method == "prepared":
                    selected = rule
            else:
                method = "direct" if expected_calls == 1 and provider is None else "prepared"
        if provider is None:
            # Native provider calibration already skips plans with fewer than 20
            # calls. Avoid rediscovering hardware for those fixed internal plans.
            provider = "axon" if method == "direct" or expected_calls < 20 else "auto"
        plan = axon.prepare_matmul(a, b, out, provider=provider, method=method, expected_calls=expected_calls)
        if selected and (plan.kernel != selected["kernel"] or plan.provider != selected["provider"]
                         or provider_identity(plan) != selected.get("provider_identity")):
            raise RuntimeError("measured provider or kernel changed, rebuild the Python profile")
        return plan
