"""Startup-only selection policy. The execution object is always an AXON native plan."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter_ns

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


def _tuning_decision(costs, calls, device, budget_us):
    """Return the reason for skipping an optional search and its *estimated* economics."""
    fields = {"baseline_ns", "candidate_ns", "fixed_ns", "transfer_ns", "repack_ns"}
    require(isinstance(costs, dict) and costs.keys() <= fields, "invalid tuning cost field")
    for key, value in costs.items():
        require(type(value) is int and value >= int(key in ("baseline_ns", "candidate_ns")),
                "tuning costs must be integer nanoseconds with positive per-call times")
    required = {"baseline_ns", "candidate_ns", "fixed_ns"}
    if device == "auto":
        required.add("transfer_ns")
    if not required <= costs.keys():
        return "cost_unknown", {}
    # fixed_ns covers the entire incremental first-use cost including the search.
    # transfer_ns and repack_ns are per-call extras outside candidate_ns.
    saving = (costs["baseline_ns"] - costs["candidate_ns"]
              - costs.get("transfer_ns", 0) - costs.get("repack_ns", 0))
    fixed = costs["fixed_ns"]
    net = calls * saving - fixed
    estimate = dict(estimated_net_ns=net, break_even_calls=fixed // saving + 1 if saving > 0 else None)
    if net <= 0:
        return "cost_unprofitable", estimate
    if budget_us and fixed > budget_us * 1000:
        return "cost_budget", estimate
    return None, estimate


class Runtime:
    """Load an optional matching policy once. Never change global thread counts or affinity."""

    def __init__(self, profile="auto", *, pool=None, device="cpu", realtime=False,
                 cache_directory=None, cache_only=False, calibrate=False, cache_size=32,
                 prepare_budget_us=0, calibration_budget_bytes=4 * 1024 * 1024, tune_kernels=False,
                 cuda_ordinal=0, tune_rounds=7):
        import axon
        require(type(cuda_ordinal) is int and 0 <= cuda_ordinal < 2**31, "invalid CUDA ordinal")
        require(type(tune_rounds) is int and 3 <= tune_rounds <= 101, "tune_rounds must be in 3..101")
        self._ordinal = cuda_ordinal
        self._rounds = tune_rounds
        require(device in ("cpu", "cuda", "auto"), "unknown device")
        require(not realtime or device == "cpu", "realtime preparation requires CPU")
        if pool is not None and not isinstance(pool, axon.BufferPool):
            raise TypeError("pool must be an axon.BufferPool")
        for v in (realtime, cache_only, calibrate, tune_kernels):
            require(type(v) is bool, "runtime switches must be booleans")
        for v in (cache_size, prepare_budget_us, calibration_budget_bytes):
            require(type(v) is int and 0 <= v <= sys.maxsize, "invalid cache size or budget")
        require(not (calibrate and cache_only), "calibration conflicts with cache_only")
        require(not realtime or not (calibrate or cache_directory is not None or tune_kernels),
                "realtime preparation forbids calibration and persistent caching")
        directory = ""
        if cache_directory is not None:
            path = Path(cache_directory).resolve(strict=True)
            require(path.is_dir() and path.stat().st_uid == os.geteuid()
                    and not path.stat().st_mode & 0o022, "use an existing private cache directory")
            directory = str(path)
        self._contexts = {}
        self._devices = {}
        self._cost_environment = None
        self._cache_size = cache_size
        self._directory = directory
        self._only = cache_only
        self._calibrate = calibrate
        self._tune = tune_kernels
        self._budgets = (prepare_budget_us, calibration_budget_bytes)
        self.last_selection = None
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

    def _cpu(self, read_only):
        import axon
        if read_only not in self._contexts:
            self._contexts[read_only] = axon._cpu_context(
                self._cache_size, self._directory, read_only, self._tune, *self._budgets)
        return self._contexts[read_only]

    def _device(self, target, calls):
        import axon
        if target == "auto":
            require(not self._only, "automatic device comparison conflicts with cache_only")
            key = (calls, frozenset(os.sched_getaffinity(0)))
        else:
            key = (1, None)
        # One explicit CUDA session and at most one comparison session.
        prior = self._devices.get(target)
        if prior is None or prior[0] != key:
            ctx = axon._device_context(device=target, expected_calls=key[0],
                                       prepare_budget_us=self._budgets[0],
                                       calibration_budget_bytes=self._budgets[1],
                                       cuda_ordinal=self._ordinal, tune_rounds=self._rounds,
                                       tune_kernels=self._tune)
            self._devices[target] = key, ctx
        return self._devices[target][1]

    @property
    def cuda(self):
        """Access explicit device-resident buffers and pinned host memory."""
        require(not self.realtime, "realtime preparation requires CPU")
        return self._device("cuda", 1)

    def clear_cache(self):
        """Drop cached selections. Live plans and explicit CUDA storage remain usable."""
        self._contexts.clear()
        self._devices.pop("auto", None)
        self._cost_environment = None

    def _cost_gate(self, costs, calls, device, a, b, out):
        """Manual estimates are call-local. Exported evidence has an exact local scope."""
        if isinstance(costs, dict) and "scope" in costs:
            start = perf_counter_ns()
            require(set(costs) == {"scope", "costs", "fingerprint"} and costs["fingerprint"] ==
                    digest({"scope": costs["scope"], "costs": costs["costs"]}),
                    "invalid tuning estimate fingerprint")
            import axon
            import numpy as np
            scope = costs["scope"]
            require(isinstance(scope, dict) and isinstance(scope.get("conditions"), dict),
                    "invalid tuning estimate scope")
            env = scope["conditions"]
            def description(array):
                return dict(shape=list(array.shape), strides=list(array.strides),
                            mod64=array.__array_interface__["data"][0] % 64)
            if (device != "cpu" or out is None or not scope.get("boot_token")
                    or scope["boot_token"] != get_boot_token()
                    or scope.get("policy_sha256") != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                    or env.get("math_build_id") != axon.math_build_id
                    or env.get("runtime_build_id") != axon.runtime_build_id or env.get("numpy") != np.__version__
                    or sorted(os.sched_getaffinity(0)) != env.get("allowed_cpus")
                    or scope.get("calls") != calls or scope.get("tune_kernels") is not self._tune
                    or scope.get("precision") != a.itemsize * 8
                    or scope.get("layout") != dict(a=description(a), b=description(b), out=description(out))):
                return "cost_unmatched", {}
            # No search can start on a negative estimate. Avoid loading inspection
            # dependencies just to decline the search. Verify the full environment
            # before authorizing it, including the cost of this check.
            skip, estimate = _tuning_decision(costs["costs"], calls, device, self._budgets[0])
            if skip:
                return skip, estimate
            if self._cost_environment is None:
                self._cost_environment = get_environment(axon, np)
            if env != self._cost_environment:
                return "cost_unmatched", {}
            measured = perf_counter_ns() - start
            skip, estimate = _tuning_decision(
                dict(costs["costs"], fixed_ns=costs["costs"]["fixed_ns"] + measured),
                calls, device, self._budgets[0])
            return skip, dict(estimate, cost_check_ns=measured)
        return _tuning_decision(costs, calls, device, self._budgets[0])

    def prepare_matmul(self, a, b, out=None, *, expected_calls=1, provider=None,
                       method="auto", device=None, pack_b=None, tuning_costs=None):
        """Bind once. Optional tuning_costs gates a search using measured ns before loading vendors."""
        import axon
        import numpy as np
        start = perf_counter_ns()
        self.last_selection = None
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
        read_only = self._only or bool(self._directory and not self._calibrate and provider != "auto")
        if pack_b is not None:
            require(pack_b in ("snapshot", "always") and provider in (None, "axon")
                    and target == "cpu" and method != "direct" and b.ndim == 2,
                    "packing requires a prepared AXON CPU plan and a shared right matrix")
            require(not self.realtime or self.pool is not None, "supply a fixed packing pool")
            context = self._cpu(read_only)
            width = b.shape[1] if pack_b == "snapshot" else axon._packing_width(
                context, b.itemsize * 8, *b.shape)
            storage = (self.pool.empty if self.pool is not None else np.empty)(
                (b.shape[0], width), dtype=b.dtype)
            plan = axon.prepare_matmul(a, b, out, provider="axon", expected_calls=expected_calls,
                                       _context=context, _packing=(pack_b, storage))
            return self._record(plan, start, "pack_" + pack_b)
        estimate = {}
        skipped = None
        if target == "auto" and tuning_costs is not None and provider is None:
            require(method != "direct" and not self._only, "invalid automatic device options")
            skipped, estimate = self._cost_gate(tuning_costs, expected_calls, target, a, b, out)
            if skipped:
                target, provider = "cpu", "axon"
        if target != "cpu":
            require(method != "direct" and provider in (None, "auto"), "conflicting CPU and device options")
            plan = axon.prepare_matmul(a, b, out, device=target, expected_calls=expected_calls,
                                       _context=self._device(target, expected_calls))
            return self._record(plan, start, "device_" + target, cached=target == "auto",
                                cuda_ordinal=self._ordinal, **estimate)
        selected = None
        reason = "realtime" if self.realtime else skipped or "explicit"
        if method == "auto":
            rule = self._match(a, b, out) if provider is None else None
            if rule and expected_calls <= rule["counts"][-1]:
                configured = self._directory or self._only or self._tune or self._budgets != (0, 4 * 1024 * 1024)
                ready = read_only in self._contexts if configured else axon._runtime_ready()
                reason = "profile_warm" if ready else "profile_cold"
                threshold = rule["warm_calls" if ready else "cold_calls"]
                method = "prepared" if threshold is not None and expected_calls >= threshold else "direct"
                provider = rule["provider"] if method == "prepared" else "axon"
                if method == "prepared":
                    selected = rule
            else:
                method = "direct" if expected_calls == 1 and provider is None else "prepared"
                if provider is None:
                    reason = "single_call" if method == "direct" else "unmeasured"
        # A count alone cannot establish whether searching pays for itself. Only a
        # caller opting into calibration or supplying costs can initiate a search.
        if provider is None:
            provider = "axon"
            if method == "prepared" and expected_calls >= 20 and (
                    self._calibrate or self._directory or self._tune or tuning_costs is not None):
                if tuning_costs is not None and not read_only:
                    skipped, estimate = self._cost_gate(tuning_costs, expected_calls, target, a, b, out)
                if skipped:
                    reason = skipped
                else:
                    provider = "auto"
                    reason = "cache_only" if read_only else "calibration"
        context = self._cpu(read_only) if method == "prepared" else None
        plan = axon.prepare_matmul(a, b, out, provider=provider, method=method,
                                   expected_calls=expected_calls, _context=context)
        if selected:
            verify = perf_counter_ns()
            if (plan.kernel != selected["kernel"] or plan.provider != selected["provider"]
                    or provider_identity(plan) != selected.get("provider_identity")):
                raise RuntimeError("measured provider or kernel changed, rebuild the Python profile")
            estimate["provider_verify_ns"] = perf_counter_ns() - verify
        return self._record(plan, start, reason, context is not None and self._cache_size > 0, **estimate)

    def _record(self, plan, start, reason, cached=False, **details):
        self.last_selection = dict(
            method=plan.method, provider=plan.provider, kernel=plan.kernel, device=plan.device,
            cache=("hit" if plan.cache_hit else "miss") if cached else "disabled",
            reason=reason, prepare_ns=perf_counter_ns() - start, **details)
        return plan

    def prepare_chain(self, matrices, out=None, *, expected_calls=1, provider=None):
        """Prepare ((A @ B) @ C) ... with private, alternating CPU scratch buffers."""
        import axon
        import numpy as np
        inputs = tuple(matrices)
        require(self.device == "cpu" and len(inputs) >= 2, "expected two or more CPU matrices")
        if any(type(x) is not np.ndarray for x in inputs):
            raise TypeError("expected plain NumPy matrices")
        a = inputs[0]
        require(all(x.ndim == 2 and x.dtype == a.dtype and min(x.shape) > 0
                    and x.flags.c_contiguous and x.flags.aligned for x in inputs)
                and a.dtype in (np.float32, np.float64), "invalid matrix chain")
        require(all(x.shape[1] == y.shape[0] for x, y in zip(inputs, inputs[1:])),
                "incompatible matrix chain dimensions")
        if out is not None:
            require(type(out) is np.ndarray and not any(np.shares_memory(x, out) for x in inputs),
                    "chain output must not overlap any input")
        require(not self.realtime or self.pool is not None or len(inputs) == 2,
                "supply a fixed pool for intermediate results")
        # No caller-visible intermediate arrays. An intermediate dies after
        # its one consumer, so arbitrarily long chains need at most two blocks.
        allocate = self.pool.empty if self.pool is not None else np.empty
        sizes = [a.shape[0] * b.shape[1] for b in inputs[1:-1]]
        scratch = [allocate((max(sizes[i::2]),), dtype=a.dtype) for i in range(min(2, len(sizes)))]
        steps = []
        for i, b in enumerate(inputs[1:]):
            dest = out if i == len(sizes) else scratch[i % 2][:sizes[i]].reshape(a.shape[0], b.shape[1])
            step = self.prepare_matmul(a, b, dest, provider=provider, expected_calls=expected_calls)
            steps.append(step)
            a = step.out
        return axon.graph(steps)

    def prepare_slots(self, pairs, *, expected_calls=1, provider=None):
        """Bind one distinct output per caller-scheduled input pair at startup."""
        plans = tuple(self.prepare_matmul(a, b, expected_calls=expected_calls, provider=provider)
                      for a, b in pairs)
        require(plans, "expected at least one input pair")
        return plans
