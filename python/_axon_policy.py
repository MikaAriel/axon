"""Startup-only selection policy. The execution object is always an AXON native plan."""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import weakref
from threading import Lock
from time import perf_counter_ns

import _axon_panels as panels
import _axon_planner as planner
from _axon_planner import Constant, HostArena, parse_limit
from _axon_environment import get_boot_token, get_environment, provider_identity

SCHEMA = "axon.python-policy.v1"
PROVIDERS = ("axon", "openblas", "onemkl")
_DEFAULT_BUDGETS = (0, 4 * 1024 * 1024)  # preparation µs, calibration bytes


def digest(doc):
    encoded = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_expected_calls(calls):
    require(type(calls) is int and 0 < calls <= sys.maxsize,
            "expected_calls must be a positive integer")


def _cache_directory(directory):
    if directory is None:
        return ""
    path = Path(directory).resolve(strict=True)
    require(path.is_dir() and path.stat().st_uid == os.geteuid()
            and not path.stat().st_mode & 0o022, "use an existing private cache directory")
    return str(path)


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
                 prepare_budget_us=_DEFAULT_BUDGETS[0], calibration_budget_bytes=_DEFAULT_BUDGETS[1],
                 tune_kernels=False, cuda_ordinal=0, tune_rounds=7, policy="auto", memory_limit=None,
                 deadline_us=None, defer_cuda_retry=False, gpu_profile=None):
        import axon
        require(policy in ("auto", "latency", "throughput", "realtime"), "unknown runtime policy")
        require(type(realtime) is bool and not (realtime and policy not in ("auto", "realtime")),
                "realtime conflicts with policy")
        require(deadline_us is None or (type(deadline_us) is int and
                0 < deadline_us <= min(sys.maxsize, (2**63-1)//1000)), "invalid deadline_us")
        self.policy = "realtime" if realtime else policy
        self.deadline_us = deadline_us
        realtime = self.policy == "realtime"
        require(type(cuda_ordinal) is int and 0 <= cuda_ordinal < 2**31, "invalid CUDA ordinal")
        require(type(tune_rounds) is int and 3 <= tune_rounds <= 101, "tune_rounds must be in 3..101")
        self._ordinal = cuda_ordinal
        self._rounds = tune_rounds
        require(device in ("cpu", "cuda", "auto"), "unknown device")
        require(not realtime or device == "cpu", "realtime preparation requires CPU")
        if pool is not None and not isinstance(pool, axon.BufferPool):
            raise TypeError("pool must be an axon.BufferPool")
        for v in (realtime, cache_only, calibrate, tune_kernels, defer_cuda_retry):
            require(type(v) is bool, "runtime switches must be booleans")
        for v in (cache_size, prepare_budget_us, calibration_budget_bytes):
            require(type(v) is int and 0 <= v <= sys.maxsize, "invalid cache size or budget")
        require(not (calibrate and cache_only), "calibration conflicts with cache_only")
        require(not realtime or not (calibrate or cache_directory is not None or tune_kernels),
                "realtime preparation forbids calibration and persistent caching")
        directory = _cache_directory(cache_directory)
        self._adaptive = None
        if not isinstance(profile, (str, os.PathLike, type(None))):
            from axon_adaptive import Profiles, _ProfileIndex
            if type(profile) is Profiles:
                require(device == "cpu" and policy == "auto" and not realtime and
                        deadline_us is None and not (directory or cache_only or calibrate
                        or tune_kernels or prepare_budget_us or gpu_profile is not None),
                        "adaptive profiles require a plain CPU runtime")
                self._adaptive = _ProfileIndex(profile, 1)
                self._reload_lock = Lock()
                self._adaptive_first = True
                profile = "off"
        self._contexts = {}
        self._panel_cache = OrderedDict()
        self._resident_cache = OrderedDict()
        self._expression_cache = OrderedDict()
        self._expression_lock = Lock()
        self._defer_cuda_retry = defer_cuda_retry
        self._resident_deferred = OrderedDict()
        self._last_panel = None
        self._build_id = None
        self._identity = object()
        self._constants = weakref.WeakSet()
        self._hardware_cache = None
        self._limit = None if memory_limit is None else parse_limit(memory_limit)
        self._budget = self._arena = None
        self.pool = pool
        self._panel_enabled = profile not in (None, "off") and not realtime
        self._panel_catalog = None
        if self._panel_enabled:
            catalog = Path(os.environ.get("AXON_PANEL_PROFILE_DIR") or
                           Path(__file__).with_name("axon-panel-policies"))
            if catalog.is_dir():
                self._panel_catalog = catalog
        if self._limit is not None or (policy != "auto" and pool is None):
            self._enable_arena()
        self._devices = {}
        self._gpu_explicit = gpu_profile is not None
        if self._gpu_explicit:
            require(not realtime and profile not in (None, "off") and deadline_us is None,
                    "a CUDA profile requires enabled profiles and no real-time deadline")
            require(isinstance(gpu_profile, (str, os.PathLike)) and bool(os.fspath(gpu_profile)),
                    "expected a CUDA profile path")
        self._gpu_profile = (gpu_profile if self._gpu_explicit else
                             os.environ.get("AXON_GPU_PROFILE") if self._panel_enabled and deadline_us is None else None)
        # Resolve the per-GPU file lazily on the first resident CUDA binding.
        self._gpu_directory = None
        if self._panel_enabled and deadline_us is None and not self._gpu_profile:
            self._gpu_directory = os.environ.get("AXON_GPU_PROFILE_DIR") or Path(__file__).with_name("axon-gpu-policies")
        self._reset_gpu_profile()
        self._cost_environment = None
        self._cache_size = cache_size
        self._directory = directory
        self._only = cache_only
        self._calibrate = calibrate
        self._tune = tune_kernels
        self._budgets = (prepare_budget_us, 0 if realtime else calibration_budget_bytes)
        self.last_selection = None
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
    def adaptive_status(self):
        """Current in-memory snapshot. Selection belongs to each native plan."""
        idx = self._adaptive
        return (dict(status="off", generation=0, rules=0) if idx is None else
                dict(status=idx.reason, generation=idx.generation, rules=len(idx.routes)))

    def reload_adaptive(self):
        """Publish one new generation for future prepares, including empty fallback."""
        require(self._adaptive is not None, "adaptive profiles are disabled")
        from axon_adaptive import _ProfileIndex
        with self._reload_lock:
            idx = self._adaptive
            self._adaptive = _ProfileIndex(idx.config, idx.generation + 1)
            return self.adaptive_status

    def _hardware(self):
        import axon
        if self._hardware_cache is None:
            self._hardware_cache = axon._hardware_profile()
        return self._hardware_cache

    @property
    def hardware_profile(self):
        """Return a snapshot. The operating system still owns affinity and thread scheduling."""
        import copy
        return copy.deepcopy(self._hardware())

    @property
    def memory_limit(self):
        if self._arena is not None:
            import axon
            return axon._budget_stats(self._budget)["limit_bytes"] + self._arena.prepaid
        hw = self._hardware()
        if hw["memory_limit"] == 0:
            raise MemoryError("cgroup permits no reservations")
        return min(x for x in (self._limit, hw["physical_memory"], hw["memory_limit"], sys.maxsize) if x)

    def _enable_arena(self, *, prepared_cpu=False):
        if self._arena is not None:
            return
        with self._expression_lock:
            if self._arena is None:
                self._init_arena(prepared_cpu)

    def _init_arena(self, prepared_cpu):
        # Avoid a second machine scan on the first ordinary CPU expression.
        # Explicit limits, external pools and policies keep their own setup.
        if (prepared_cpu and self.device == "cpu" and self.policy == "auto"
                and self.pool is None and self._limit is None and self._hardware_cache is None
                and not self._contexts and not self._only and not self._directory
                and not self._tune and not self._calibrate and self._policy is None
                and self._budgets == _DEFAULT_BUDGETS):
            import axon
            cpu, budget, hardware_ns = axon._cpu_arena(self._cache_size)
            arena = HostArena(axon._budget_stats(budget)["limit_bytes"], None, budget=budget)
            self._budget = budget
            self._contexts[False] = cpu
            self._arena_hardware_ns = hardware_ns
        else:
            arena = HostArena(self.memory_limit, self.pool)
            self._budget = arena.budget
            # An earlier fixed plan may have created a context with no budget.
            # Existing plans retain their own lifetime. New plans must charge here.
            self._contexts.clear()
        self._arena = arena  # Publish the arena only after its context and budget.

    def _allocate(self, shape, dtype, *, optional=False):
        store = self._arena or self.pool
        if store is not None:
            try:
                return store.empty(shape, dtype=dtype)
            except (BlockingIOError, MemoryError):
                # A cached panel may outlive all its plans. Active plans keep
                # their own leases even if we forget the cached reference.
                if optional or not any(w._panel is not None for w in self._constants):
                    raise
                for w in list(self._constants):
                    w.clear()
            return store.empty(shape, dtype=dtype)
        import numpy as np
        return np.empty(shape, dtype=dtype)

    def memory_stats(self):
        """AXON-managed host bytes, excluding user arrays and external providers."""
        if self._arena is not None:
            return self._arena.stats()
        return self.pool.stats() if self.pool else {"limit_bytes": self.memory_limit, "reserved_bytes": 0}

    def constant(self, b):
        """Snapshot a 2-D CPU operand once. Subsequent changes to the source are ignored."""
        import numpy as np
        if type(b) is not np.ndarray:
            raise TypeError("constant requires a plain NumPy array")
        require(b.ndim == 2 and min(b.shape) > 0 and b.dtype in (np.float32, np.float64),
                "expected a nonempty 2-D native float matrix")
        if self.pool is None:
            self._enable_arena()
        value = self._allocate(b.shape, b.dtype)
        np.copyto(value, b, casting="no")
        value.flags.writeable = False
        weight = Constant(self._identity, value)
        self._constants.add(weight)
        return weight

    def _planner_id(self):
        import axon
        if self._build_id is None:
            state = hashlib.sha256()
            for source in (__file__, panels.__file__, planner.__file__, axon.__file__):
                state.update(hashlib.sha256(Path(source).read_bytes()).digest())
            self._build_id = state.hexdigest()
        return self._build_id

    @property
    def panel_profile(self):
        """Copy of the latest measured or loaded panel record, without user data."""
        import copy
        return copy.deepcopy(self._last_panel)

    def _constant_plan(self, weight, a, out, calls, ctx, skipped):
        import axon
        b = weight._array
        info, reason = panels.select(self, ctx, a, b, out, calls, skipped)
        if info:
            # Optional acceleration must never consume a required output or
            # change the input contract under memory pressure.
            if self.pool is not None and info["packed_bytes"] > self.pool.stats()["block_bytes"]:
                return None, {"panel_reason": "memory_budget"}
            try:
                panel, reused = weight.bind(self, ctx, a.size // b.shape[0], info)
            except (MemoryError, BlockingIOError):
                return None, {"panel_reason": "memory_budget"}
            plan = axon.prepare_matmul(a, b, out, provider="axon", expected_calls=calls,
                                       _context=ctx, _packing=("shared", panel))
            return plan, dict(panel_reason=reason, panel_reused=reused, panel=info, panel_variant=info["variant"])
        return None, {"panel_reason": reason, "panel_reused": False}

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

    def _profile_warm(self, read_only):
        """Configured CPU plans use a runtime-local context for the warm threshold."""
        if (self._budget is not None or self._directory or self._only or self._tune
                or self._budgets != _DEFAULT_BUDGETS):
            return read_only in self._contexts
        import axon
        return axon._runtime_ready()

    def _cpu(self, read_only):
        import axon
        if read_only not in self._contexts:
            self._contexts[read_only] = axon._cpu_context(
                self._cache_size, self._directory, read_only, self._tune, *self._budgets, self._budget,
                self._calibrate)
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
                                       tune_kernels=self._tune, _budget=self._budget)
            self._devices[target] = key, ctx
        return self._devices[target][1]

    @property
    def cuda(self):
        """Access explicit device-resident buffers and pinned host memory."""
        require(not self.realtime, "realtime preparation requires CPU")
        return self._device("cuda", 1)

    def prepare_gemm_pipeline(self, rows, fixed_b, *, slots=2, budget_bytes=None,
                              async_capacity=0, pinned_budget_bytes=None):
        """Bind fixed FP32 weights and one or two transfer slots for changing host inputs."""
        require(not self.realtime and self.deadline_us is None, "CUDA batches do not support deadlines")
        require(type(rows) is int and 0 < rows <= 2**31 - 1 and type(slots) is int and slots in (1, 2),
                "expected positive rows and one or two slots")
        require(budget_bytes is None or type(budget_bytes) is int and 0 < budget_bytes <= sys.maxsize,
                "invalid pipeline budget")
        options = {} if budget_bytes is None else {"budget_bytes": budget_bytes}
        require(type(async_capacity) is int and 0 <= async_capacity <= sys.maxsize,
                "expected a nonnegative async_capacity")
        require(pinned_budget_bytes is None or
                type(pinned_budget_bytes) is int and 0 <= pinned_budget_bytes <= sys.maxsize,
                "invalid pinned_budget_bytes")
        if async_capacity or pinned_budget_bytes is not None:
            import numpy as np
            require(type(fixed_b) is np.ndarray and fixed_b.ndim == 2 and
                    fixed_b.dtype == np.float32 and min(fixed_b.shape) > 0,
                    "expected FP32 fixed_b")
            k, n = fixed_b.shape
            frame = rows * (k + n) * 4
            if pinned_budget_bytes is not None and pinned_budget_bytes < slots * frame + fixed_b.nbytes:
                raise MemoryError("pinned budget cannot fit fixed staging buffers")
            if async_capacity * frame > sys.maxsize or (budget_bytes is not None and
                    (4 << 20) + 2 * fixed_b.nbytes + (2 * slots + async_capacity)*frame > budget_bytes):
                raise MemoryError("pipeline capacity exceeds budget")
        if pinned_budget_bytes is not None:
            options["pinned_budget_bytes"] = pinned_budget_bytes
        plan = self.cuda.prepare_gemm_pipeline(rows, fixed_b, slots=slots, **options)
        if async_capacity:
            plan.reserve_async(async_capacity, pinned_budget_bytes=pinned_budget_bytes)
        return plan

    def prepare_linear(self, x, weight, bias=None, *, out=None, expected_calls=1,
                       replay=False, fuse_bias=False):
        """Bind device X[M,K] @ weight[N,K].T plus optional bias[1,N].

        By default the product is rounded separately before adding bias.
        Explicit fuse_bias permits cuBLASLt epilogue rounding when supported.
        """
        from _axon_resident import linear
        return linear(self, x, weight, bias, out, expected_calls, replay, fuse_bias)

    def prepare_transpose(self, a, *, out=None, expected_calls=1):
        """Bind a resident CUDA matrix and a reusable transposed output."""
        from _axon_resident import row
        return row(self, "transpose", a, None, None, out, 1.0, expected_calls)

    def prepare_masked_pool(self, scores, mask, values, *, out=None, scale=1.0, expected_calls=1):
        """Bind (M,K) scores and mask with (M*K,N) resident values, returning (M,N)."""
        from _axon_resident import row
        return row(self, "masked_pool", scores, mask, values, out, scale, expected_calls)

    def _reset_gpu_profile(self):
        self._gpu_pid = None
        self._gpu_rules = None
        self.gpu_profile_status = "pending" if self._gpu_profile or self._gpu_directory else "disabled"

    def clear_cache(self):
        """Drop cached selections. Live plans and explicit CUDA storage remain usable."""
        self._contexts.clear()
        self._panel_cache.clear()
        self._resident_cache.clear()
        with self._expression_lock:
            self._expression_cache.clear()
        self._reset_gpu_profile()
        self._resident_deferred.clear()
        self._last_panel = None
        for b in list(self._constants):
            b.clear()
        if self._arena is not None:
            self._arena.release_idle()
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

    def _narrow_provider(self, base, a, b, calls, context):
        """Sample the scalar tail with bounded private rows, never with caller data."""
        import axon
        from statistics import median
        start = perf_counter_ns()
        m, k = a.shape
        n = b.shape[1]
        rows = 4096
        groups = m // rows  # do not credit the unmeasured remainder
        # The existing C++ provider comparison also needs calibration scratch.
        if (rows * (k + n) + k * n) * a.itemsize * 3 > self._budgets[1]:
            return base, {}
        try:
            left, right, target = (self._allocate(shape, a.dtype) for shape in
                                   ((rows, k), (k, n), (rows, n)))
            left.fill(1)
            right.fill(1)
            def sample(provider):
                plan = axon.prepare_matmul(left, right, target, provider=provider,
                                           expected_calls=calls, _context=context)
                target.fill(0)
                if not (plan.execute() == k).all():
                    raise ValueError("provider probe returned an incorrect result")
                times = []
                for _ in range(5):
                    before = perf_counter_ns()
                    plan.execute()
                    times.append(perf_counter_ns()-before)
                return plan.provider, median(times)
            _, baseline = sample("axon")
            winner, candidate = sample("auto")
            if winner == "axon" or candidate * 2 >= baseline:
                return base, {}
            alternate = axon.prepare_matmul(a, b, base.out, provider=winner,
                                            expected_calls=calls, _context=context)
        except (MemoryError, BlockingIOError, RuntimeError):
            return base, {}
        fixed = perf_counter_ns()-start
        # Same CPU arrays. The probe changes neither the number of copies nor
        # device transfers. Require 2x headroom on projected net savings.
        saving = (baseline-candidate)*groups
        estimate = dict(sample_rows=rows, sample_base_ns=baseline, sample_candidate_ns=candidate,
                        sample_setup_ns=fixed, break_even_calls=fixed//saving+1)
        return (alternate if calls * saving >= 2 * fixed else base), estimate

    def prepare_matmul(self, a, b, out=None, *, expected_calls=1, provider=None,
                       method="auto", device=None, pack_b=None, tuning_costs=None):
        """Bind once. Optional tuning_costs gates a search using measured ns before loading vendors."""
        import axon
        import numpy as np
        start = perf_counter_ns()
        self.last_selection = self._last_panel = None
        index = self._adaptive
        if index is not None:
            # Direct does not create a CPU context. Claim the first prepare
            # once, including concurrent attempts. Reload never resets it.
            with self._expression_lock:
                phase = "new_shape" if self._contexts else "fresh" if self._adaptive_first else None
                self._adaptive_first = False
            if out is None or device is not None or phase is None:
                index = None
        constant = b if isinstance(b, Constant) else None
        if constant is not None:
            require(constant._owner is self._identity, "constant belongs to a different Runtime")
            require(pack_b is None, "packing is managed by the constant")
            b = constant._array
        _check_expected_calls(expected_calls)
        require(method in ("auto", "prepared", "direct"), "invalid method")
        target = self.device if device is None else device
        require(target in ("cpu", "auto", "cuda"), "invalid device")
        if isinstance(a, axon.DeviceArray) or isinstance(b, axon.DeviceArray):
            require(isinstance(a, axon.DeviceArray) and isinstance(b, axon.DeviceArray) and
                    (out is None or isinstance(out, axon.DeviceArray)), "cannot mix host and device operands")
            require(not self.realtime and self.deadline_us is None and device != "cpu" and
                    method != "direct" and provider is None and pack_b is None and tuning_costs is None,
                    "unsupported options for device-resident inputs")
            import _axon_resident as resident
            return resident.product(self, a, b, out, expected_calls)
        if self.realtime:
            require(target == "cpu" and provider in (None, "axon") and method != "direct",
                    "realtime preparation requires a fixed AXON CPU plan")
            require(out is not None or self.pool is not None or self._arena is not None, "supply a reusable output or a fixed pool")
            method, provider = "prepared", "axon"
        if type(a) is not np.ndarray or type(b) is not np.ndarray:
            raise TypeError("expected plain NumPy arrays")
        if a.dtype not in (np.float32, np.float64) or b.dtype != a.dtype:
            raise TypeError("expected matching native float32 or float64 inputs")
        if out is None and (self.pool is not None or self._arena is not None or self._policy is not None):
            require(a.ndim in (2, 3) and 1 <= b.ndim <= a.ndim and a.shape[-1] == b.shape[-2 if b.ndim > 1 else 0]
                    and (b.ndim < 3 or a.shape[0] == b.shape[0]), "incompatible matrix dimensions")
            shape = a.shape[:-1] + (() if b.ndim == 1 else (b.shape[-1],))
            out = self._allocate(shape, a.dtype)
        if out is not None and (type(out) is not np.ndarray or out.dtype != a.dtype):
            raise TypeError("expected a NumPy output array with matching dtype")
        read_only = self._only or bool(self._directory and not self._calibrate and provider != "auto")
        narrow = (provider is None and target == "cpu" and method == "auto" and
                  self.policy == "auto" and self._panel_enabled and self._policy is None and
                  not read_only and not self._directory and not self._calibrate and not self._tune and
                  self._limit is None and self.pool is None and self.deadline_us is None and
                  self._budgets == _DEFAULT_BUDGETS and pack_b is None and tuning_costs is None and
                  expected_calls >= 8 and getattr(axon, "_cpu_blas", False) and
                  a.ndim == b.ndim == 2 and a.dtype == np.float32 and
                  a.shape[0] >= 32768 and expected_calls * a.shape[0] >= (1 << 21) and
                  8 <= a.shape[1] <= 64 and 1 < b.shape[1] < 8)
        panel_details = {}
        if constant is not None and provider in (None, "axon") and target == "cpu" and method != "direct":
            require(a.ndim in (2, 3) and min(a.shape) > 0 and a.shape[-1] == b.shape[0] and
                    out.shape == a.shape[:-1] + (b.shape[1],), "incompatible matrix dimensions")
            require(a.flags.c_contiguous and a.flags.aligned and out.flags.c_contiguous and
                    out.flags.aligned and out.flags.writeable and not np.shares_memory(a, out)
                    and not np.shares_memory(b, out), "invalid constant plan layout or output overlap")
            skipped = "cache_only" if read_only else None
            if tuning_costs is not None and not self.realtime and not read_only:
                skipped, _ = self._cost_gate(tuning_costs, expected_calls, target, a, b, out)
            plan, panel_details = self._constant_plan(constant, a, out, expected_calls, self._cpu(read_only), skipped)
            if plan is not None:
                return self._record(plan, start, "constant", **panel_details)
            panel_details.update(panel_variant="plain", panel_reused=False)
            provider, method = "axon", "prepared"
        if pack_b is not None:
            require(pack_b in ("snapshot", "always") and provider in (None, "axon")
                    and target == "cpu" and method != "direct" and b.ndim == 2,
                    "packing requires a prepared AXON CPU plan and a shared right matrix")
            require(not self.realtime or self.pool is not None or self._arena is not None, "supply a fixed packing pool")
            context = self._cpu(read_only)
            width = b.shape[1] if pack_b == "snapshot" else axon._packing_width(
                context, b.itemsize * 8, *b.shape)
            storage = self._allocate((b.shape[0], width), b.dtype)
            plan = axon.prepare_matmul(a, b, out, provider="axon", expected_calls=expected_calls,
                                       _context=context, _packing=(pack_b, storage))
            return self._record(plan, start, "pack_" + pack_b)
        estimate = {}
        skipped = None
        if target == "auto" and tuning_costs is not None and provider is None:
            require(method != "direct" and not self._only, "invalid automatic device options")
            skipped, estimate = self._cost_gate(tuning_costs, expected_calls, target, a, b, out)
            if skipped:
                prior = self._devices.get("auto")
                if prior and prior[0] == (expected_calls, frozenset(os.sched_getaffinity(0))):
                    reused = axon.prepare_matmul(a, b, out, device="auto", expected_calls=expected_calls,
                                                 _context=prior[1], _reuse_only=True)
                    if reused.cache_hit:
                        return self._record(reused, start, "device_reused", True, cuda_ordinal=self._ordinal)
                    del reused
                target, provider = "cpu", "axon"
        if target != "cpu":
            require(method != "direct" and provider in (None, "auto"), "conflicting CPU and device options")
            plan = axon.prepare_matmul(a, b, out, device=target, expected_calls=expected_calls,
                                       _context=self._device(target, expected_calls))
            return self._record(plan, start, "device_" + target, cached=target == "auto",
                                cuda_ordinal=self._ordinal, **estimate)
        selected = None
        reuse_only = False
        reason = "constant" if panel_details else ("realtime" if self.realtime else skipped or "explicit")
        if (index is not None and index.routes and method == "auto" and provider is None and
                constant is None and pack_b is None and tuning_costs is None and target == "cpu"):
            route = index.lookup(self, a, b, out, expected_calls, phase)
            if route:
                method, provider, reason = route, "axon", "adaptive_total"
        if method == "auto":
            rule = self._match(a, b, out) if provider is None else None
            if rule and expected_calls <= rule["counts"][-1]:
                ready = self._profile_warm(read_only)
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
        # An explicit throughput objective permits the existing bounded CPU
        # provider comparison for long batches. Estimates still veto new work.
        if provider is None:
            provider = "axon"
            sustained = self.policy == "throughput" and self._panel_enabled and expected_calls >= 10000
            if method == "prepared" and expected_calls >= 20 and (
                    sustained or self._calibrate or self._directory or self._tune or tuning_costs is not None):
                if tuning_costs is not None and not read_only:
                    skipped, estimate = self._cost_gate(tuning_costs, expected_calls, target, a, b, out)
                if skipped:
                    reason = skipped
                    if read_only in self._contexts or self._directory:
                        provider, reuse_only = "auto", True
                else:
                    provider = "auto"
                    reason = "cache_only" if read_only else "calibration"
            elif (method == "prepared" and expected_calls >= 20 and self._panel_enabled
                  and self.policy == "auto" and self.pool is None and self._budget is None
                  and self.deadline_us is None and not read_only and self._budgets == _DEFAULT_BUDGETS
                  and a.ndim == b.ndim == 2 and min(*a.shape, *b.shape) >= 256 and axon._dense_blas):
                provider, reason = "auto", "dense_default"
        context = self._cpu(read_only) if method == "prepared" else None
        plan = axon.prepare_matmul(a, b, out, provider=provider, method=method,
                                   expected_calls=expected_calls, _context=context, _reuse_only=reuse_only)
        if narrow and plan.kernel == "baseline" and plan.provider == "axon":
            plan, trial = self._narrow_provider(plan, a, b, expected_calls, context)
            if trial:
                estimate.update(trial)
                reason = "narrow_measured" if plan.provider != "axon" else "narrow_setup_cost"
        if selected:
            verify = perf_counter_ns()
            if (plan.kernel != selected["kernel"] or plan.provider != selected["provider"]
                    or provider_identity(plan) != selected.get("provider_identity")):
                raise RuntimeError("measured provider or kernel changed, rebuild the Python profile")
            estimate["provider_verify_ns"] = perf_counter_ns() - verify
        return self._record(plan, start, reason, context is not None and self._cache_size > 0, **estimate, **panel_details)

    def _record(self, plan, start, reason, cached=False, **details):
        if self.deadline_us is not None:
            import axon
            axon._deadline(plan, self.deadline_us)
        self.last_selection = dict(
            policy=self.policy, deadline_us=self.deadline_us,
            method=plan.method, provider=plan.provider, kernel=plan.kernel, device=plan.device,
            cache=("hit" if plan.cache_hit else "miss") if cached else "disabled",
            reason=reason, prepare_ns=perf_counter_ns() - start, **details)
        return plan

    def prepare_chain(self, matrices, out=None, *, expected_calls=1, provider=None):
        """Prepare ((A @ B) @ C) ... on CPU or on one resident CUDA context."""
        import axon
        import numpy as np
        operands = tuple(matrices)
        self.last_selection = self._last_panel = None
        _check_expected_calls(expected_calls)
        require(len(operands) >= 2, "expected two or more matrices")
        if any(isinstance(x, axon.DeviceArray) for x in operands):
            require(all(isinstance(x, axon.DeviceArray) for x in operands) and
                    (out is None or isinstance(out, axon.DeviceArray)), "cannot mix host and device operands")
            require(not self.realtime and self.deadline_us is None and provider is None,
                    "unsupported options for device-resident inputs")
            import _axon_resident as resident
            return resident.chain(self, operands, out, expected_calls)
        require(self.device == "cpu", "host chains require a CPU runtime")
        require(not isinstance(operands[0], Constant) and all(
            x._owner is self._identity for x in operands if isinstance(x, Constant)),
            "constants must be right operands of this Runtime")
        inputs = tuple(x._array if isinstance(x, Constant) else x for x in operands)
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
        require(not self.realtime or self.pool is not None or self._arena is not None or len(inputs) == 2,
                "supply a fixed pool for intermediate results")
        # No caller-visible intermediate arrays. An intermediate dies after
        # its one consumer, so arbitrarily long chains need at most two blocks.
        allocate = self._allocate
        sizes = [a.shape[0] * b.shape[1] for b in inputs[1:-1]]
        scratch = [allocate((max(sizes[i::2]),), dtype=a.dtype) for i in range(min(2, len(sizes)))]
        if out is None and (self.pool is not None or self._arena is not None):
            # A packed weight must never take the last required output slot.
            out = allocate((a.shape[0], inputs[-1].shape[1]), a.dtype)
        steps = []
        for i, b in enumerate(operands[1:]):
            dest = out if i == len(sizes) else scratch[i % 2][:sizes[i]].reshape(a.shape[0], b.shape[1])
            step = self.prepare_matmul(a, b, dest, provider=provider, expected_calls=expected_calls,
                                       device="cpu")
            steps.append(step)
            a = step.out
        graph = axon.graph(steps)
        if self.deadline_us is not None:
            axon._deadline(graph, self.deadline_us)
        return graph

    def prepare_cuda_slots(self, matrices, *, slots=1, expected_calls=1, mode="auto",
                           stage_host=False):
        """Prepare one CUDA chain per slot. Supply DeviceArrays and one NumPy input template.

        The NumPy matrix specifies shape and dtype only. Each call to slot.execute(x)
        or 'with slot.borrow(x) as y' uploads x into that slot's private device buffer.
        Keep shared matrices unchanged while any slot is in use. Counts are per slot.
        For ordinary NumPy endpoints, stage_host=True reserves page-locked staging
        matrices once. Leave it off for arrays already allocated by rt.cuda.pinned.
        """
        import axon
        import numpy as np
        from _axon_resident import bind_slots
        self.last_selection = self._last_panel = None
        require(not self.realtime and self.deadline_us is None, "unsupported CUDA slot policy")
        require(type(slots) is int and 0 < slots <= sys.maxsize, "slots must be a positive integer")
        require(type(stage_host) is bool, "stage_host must be a boolean")
        _check_expected_calls(expected_calls)
        require(mode in ("auto", "chained", "replay", "staged"), "unknown CUDA slot mode")
        operands = tuple(matrices)
        dynamic = [i for i, x in enumerate(operands) if type(x) is np.ndarray]
        require(len(operands) >= 2 and len(dynamic) == 1 and
                all(type(x) is np.ndarray or isinstance(x, axon.DeviceArray) for x in operands),
                "expected one NumPy template and one or more CUDA matrices")
        template = operands[dynamic[0]]
        require(template.ndim == 2 and min(template.shape) > 0 and
                template.dtype in (np.float32, np.float64) and template.flags.c_contiguous and
                template.flags.aligned, "invalid CUDA input template")
        require(all(x.dtype == template.dtype for x in operands) and
                all(a.shape[1] == b.shape[0] for a, b in zip(operands, operands[1:])),
                "incompatible CUDA slot matrices")
        return bind_slots(self, operands, dynamic[0], slots, expected_calls, mode, stage_host)

    def prepare_slots(self, pairs, *, expected_calls=1, provider=None):
        """Bind one distinct output per caller-scheduled input pair at startup."""
        import numpy as np
        pairs = tuple(pairs)
        require(pairs, "expected at least one input pair")
        outputs = [None] * len(pairs)
        if any(isinstance(b, Constant) for _, b in pairs):
            for i, (a, b) in enumerate(pairs):
                if type(a) is np.ndarray and (type(b) is np.ndarray or isinstance(b, Constant)):
                    require(a.ndim in (2, 3) and 1 <= len(b.shape) <= a.ndim and
                            a.shape[-1] == b.shape[-2 if len(b.shape) > 1 else 0], "invalid slot dimensions")
                    shape = a.shape[:-1] + (b.shape[-1:] if len(b.shape) > 1 else ())
                    outputs[i] = self._allocate(shape, a.dtype)
        return tuple(self.prepare_matmul(a, b, out, expected_calls=expected_calls, provider=provider)
                     for (a, b), out in zip(pairs, outputs))
