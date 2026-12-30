"""Bounded, opt-in AXON workload analysis and preparation-time policy.

No global hooks, hardware probes or filesystem activity on import. A tuning
decision is a proposal. Only a separately validated, exact, local receipt
can change the next preparation. Timing units are integer nanoseconds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, KW_ONLY
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import stat
import time

from axon_execution import digest, fingerprint, integer, require, valid_hash

SCHEMA = "axon.adaptive.1"
MAX_EVENTS = 4096
MAX_CANDIDATES = 16
MAX_BYTES = 16384
MAX_TTL = 7 * 86400
HOST = {"cpu", "cpu1", "cpu2", "cpu4", "blas1", "blas2", "blas4", "direct", "prepared",
        "inference_tile", "inference_session"}
ROUTES = HOST | {"staged", "dma", "pinned", "duplex", "mapped", "zero_copy", "gdr", "split", "reuse", "lt",
                 "inference_cuda_search"}


@dataclass(frozen=True, slots=True)
class Candidate:
    """A measured execution, including actual dispatch, copies, waits and output assembly.

    ordered certifies a checked alias, ownership, visibility and fence contract.
    Component fields are optional, jointly timed critical-path costs. They may
    veto an optimistic end-to-end estimate, never discount a measured latency.
    """
    route: str
    setup_ns: int
    p50_ns: int
    p99_ns: int
    n: int
    _: KW_ONLY
    correct: bool = False
    ordered: bool = False
    available: bool = False
    pinned_bytes: int = 0
    device_bytes: int = 0
    bar_bytes: int = 0
    cpu_ns: int = 0
    gpu_ns: int = 0
    transfer_ns: int = 0
    queue_ns: int = 0
    overlap_ns: int = 0
    sync_ns: int = 0
    misses: int = 0

    def tail_ns(self):
        components = (self.cpu_ns + self.gpu_ns + self.transfer_ns - self.overlap_ns
                      + self.queue_ns + self.sync_ns)
        return max(self.p99_ns, components)

    def cost(self, calls):
        """Setup + execution cost for all calls (not a statistical confidence bound)."""
        return self.tail_ns() * calls + self.setup_ns


def _admit(c, pinned, device, bar):
    if type(c) is not Candidate or type(c.route) is not str or c.route not in ROUTES:
        return False
    if c.correct is not True or c.ordered is not True or c.available is not True:
        return False
    if not all(integer(v) for v in (c.setup_ns, c.p50_ns, c.p99_ns, c.n, c.misses, c.cpu_ns,
                                    c.gpu_ns, c.transfer_ns, c.queue_ns, c.overlap_ns, c.sync_ns,
                                    c.pinned_bytes, c.device_bytes, c.bar_bytes)):
        return False
    work = (c.cpu_ns, c.gpu_ns, c.transfer_ns)
    if not (0 < c.p50_ns <= c.p99_ns and c.n and c.misses <= c.n and
            integer(sum(work)) and c.overlap_ns <= sum(work) - max(work) and
            integer(c.tail_ns()) and c.pinned_bytes <= pinned and
            c.device_bytes <= device and c.bar_bytes <= bar):
        return False
    if c.route in {"mapped", "zero_copy", "pinned", "staged", "duplex"} and not c.pinned_bytes:
        return False
    if c.route in {"dma", "lt", "split", "gdr", "reuse", "pinned", "staged", "duplex"} and not c.device_bytes:
        return False
    if c.route in HOST and c.device_bytes:
        return False
    if c.route == "inference_cuda_search" and not (c.pinned_bytes and c.device_bytes):
        return False
    if c.bar_bytes or c.route == "gdr":
        return c.route in {"gdr", "split"} and c.bar_bytes >= 65536
    return True


def choose(baseline, candidates, *, calls, pinned_bytes, device_bytes, bar_bytes=0,
           mode="off", realtime=False, deadline_ns=None):
    """Compare bounded, already measured alternatives. No benchmarking or dispatch here."""
    if (mode != "tune" or realtime is not False or not integer(calls, 1)
            or not all(integer(v) for v in (pinned_bytes, device_bytes, bar_bytes))
            or not (deadline_ns is None or integer(deadline_ns, 1))
            or type(candidates) not in (list, tuple) or len(candidates) > MAX_CANDIDATES
            or not _admit(baseline, pinned_bytes, device_bytes, bar_bytes)):
        return baseline
    seen = {baseline.route}
    best = baseline
    for c in candidates:
        if not _admit(c, pinned_bytes, device_bytes, bar_bytes):
            continue
        if c.route in seen:
            return baseline
        seen.add(c.route)
        if (c.n != baseline.n or c.misses > baseline.misses
                or c.p50_ns > baseline.p50_ns or c.p99_ns > baseline.p99_ns
                or (deadline_ns is not None and (c.tail_ns() > deadline_ns or c.misses))
                or c.setup_ns + calls*c.p50_ns > baseline.setup_ns + calls*baseline.p50_ns
                or c.setup_ns + calls*c.p99_ns >= baseline.setup_ns + calls*baseline.p99_ns):
            continue
        if c.cost(calls) < best.cost(calls):
            best = c
    return best


@dataclass(frozen=True, slots=True)
class TotalRun:
    """One matched process session. candidate.n counts the first call.

    Measure total on a single clock through consumption of the last result.
    setup ends before call 1. p50/p99 cover all N calls. warm_p50 excludes
    call 1 and is optional, for the break-even diagnostic only.
    """
    candidate: Candidate
    total_ns: int
    first_ns: int
    key: str
    session: int
    state: str
    _: KW_ONLY
    direct: bool = True
    warm_p50_ns: int = 0


@dataclass(frozen=True, slots=True)
class TotalDecision:
    accepted: bool
    reason: str
    break_even_calls: int | None = None


def break_even_calls(base_start_ns, alt_start_ns, base_warm_ns, alt_warm_ns):
    """First strictly faster N, using setup + first + (N - 1) * warm p50.

    An estimate for choosing subsequent experiments. Missing warm samples,
    nonpositive savings and unrepresentable crossings have no estimate.
    """
    if (not all(integer(x, 1) for x in
                (base_start_ns, alt_start_ns, base_warm_ns, alt_warm_ns))
            or base_warm_ns <= alt_warm_ns):
        return None
    if alt_start_ns < base_start_ns:
        return 1
    n = (alt_start_ns-base_start_ns)//(base_warm_ns-alt_warm_ns) + 2
    return n if integer(n) else None


def _timing_ok(run, calls):
    c = run.candidate
    if not (integer(run.first_ns, 1) and integer(run.total_ns, 1) and
            integer(run.warm_p50_ns) and c.n == calls):
        return False
    elapsed = run.total_ns - c.setup_ns
    if elapsed < max(run.first_ns, c.p99_ns):
        return False
    if calls == 1:
        return not run.warm_p50_ns and run.first_ns == c.p50_ns == c.p99_ns
    return elapsed - run.first_ns >= max(calls-1, run.warm_p50_ns)


def assess_total(train, holdout, *, key, state, calls, pinned_bytes, device_bytes, bar_bytes=0,
                 mode="off", realtime=False, deadline_ns=None):
    """Veto a proposal using independent paired end-to-end measurements.

    Each item is (baseline, alternative), both TotalRun. Callers attest
    independent processes, balanced order and exact workload identity.
    The diagnostic crossing uses training sessions only. Never launches work,
    writes a profile, or enables a route by default.
    """
    if mode != "tune" or realtime is not False:
        return TotalDecision(False, "disabled")
    if (not valid_hash(key) or state not in ("fresh", "new_shape", "reuse")
            or not integer(calls, 1) or not all(integer(x) for x in
            (pinned_bytes, device_bytes, bar_bytes))
            or not (deadline_ns is None or integer(deadline_ns, 1))):
        return TotalDecision(False, "invalid_request")
    if (type(train) not in (list, tuple) or type(holdout) not in (list, tuple)
            or not 1 <= len(train) <= MAX_CANDIDATES or not 6 <= len(holdout) <= 32):
        return TotalDecision(False, "insufficient_sessions")
    if calls * len(holdout) < 100:
        return TotalDecision(False, "insufficient_tail")
    seen = set()
    routes = None
    crossing = 0
    for index, pair in enumerate((*train, *holdout)):
        if (type(pair) not in (list, tuple) or len(pair) != 2 or
                not all(type(r) is TotalRun and type(r.candidate) is Candidate for r in pair)):
            return TotalDecision(False, "invalid_run")
        a, b = pair
        if any(r.key != key or r.state != state for r in pair):
            return TotalDecision(False, "identity")
        if (not all(integer(r.session, 1) for r in pair) or a.session != b.session
                or a.session in seen):
            return TotalDecision(False, "session")
        seen.add(a.session)
        if any(r.direct is not True for r in pair):
            return TotalDecision(False, "indirect")
        if not all(_admit(r.candidate, pinned_bytes, device_bytes, bar_bytes) for r in pair):
            return TotalDecision(False, "ineligible")
        if not all(_timing_ok(r, calls) for r in pair):
            return TotalDecision(False, "invalid_timing")
        base, alt = a.candidate, b.candidate
        if base.route == alt.route:
            return TotalDecision(False, "same_route")
        if routes is not None and routes != (base.route, alt.route):
            return TotalDecision(False, "route_drift")
        routes = base.route, alt.route
        if index < len(train):
            n = break_even_calls(base.setup_ns+a.first_ns, alt.setup_ns+b.first_ns,
                                 a.warm_p50_ns, b.warm_p50_ns)
            crossing = max(crossing, n) if crossing is not None and n is not None else None
        if deadline_ns is not None and (alt.misses or max(b.first_ns, alt.tail_ns()) > deadline_ns):
            return TotalDecision(False, "deadline", crossing)
        if b.total_ns >= a.total_ns:
            return TotalDecision(False, "total", crossing)
        if alt.route == "duplex" and (base.route != "pinned" or
                alt.pinned_bytes < base.pinned_bytes or alt.device_bytes < base.device_bytes or
                b.total_ns*10 > a.total_ns*9):
            return TotalDecision(False, "duplex_gain", crossing)
        if alt.p99_ns > base.p99_ns:
            return TotalDecision(False, "p99", crossing)
        if choose(base, [alt], mode="tune", calls=calls, pinned_bytes=pinned_bytes,
                  device_bytes=device_bytes, bar_bytes=bar_bytes, deadline_ns=deadline_ns) is not alt:
            return TotalDecision(False, "proposal", crossing)
    # Exact median paired ratio. No floating-point rounding near 0.9.
    from fractions import Fraction
    ratios = sorted(Fraction(b.total_ns, a.total_ns) for a, b in holdout)
    if 5 * (ratios[(len(ratios)-1)//2] + ratios[len(ratios)//2]) > 9:
        return TotalDecision(False, "insufficient_gain", crossing)
    return TotalDecision(True, "qualified", crossing)


def workload_key(*, app, graph, dtype, shape, workload, device, driver, abi, topology,
                 calls, version=1):
    """Digest an exact identity. Use a stable UUID token, never an ordinal alone."""
    labels = (app, workload, device, driver, abi, topology)
    require(all(type(v) is str and 0 < len(v) <= 512 and v.strip().lower() not in
                ("", "unknown", "n/a", "none") for v in labels), "missing workload identity")
    require(valid_hash(graph) and dtype in ("f32", "f64", "float32", "float64") and
            type(shape) in (tuple, list) and 1 <= len(shape) <= 8 and
            all(integer(s, 1) for s in shape) and integer(calls, 1) and integer(version, 1),
            "invalid graph, dtype, shape or version")
    return digest([SCHEMA, version, graph, dtype, shape, calls, *labels])


def _open_root(root):
    path = Path(root).absolute()
    require(path.resolve(strict=True) == path, "profile directory must be canonical")
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        os.close(fd)
        raise ValueError("private profile directory required")
    return fd


def _read(fd, key):
    require(valid_hash(key), "invalid adaptive key")
    with os.fdopen(os.open(key+".json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                           dir_fd=fd), "rb") as f:
        st = os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and 0 < st.st_size <= MAX_BYTES
                and not st.st_mode & 0o077 and st.st_uid == os.geteuid(), "untrusted profile file")
        raw = f.read(MAX_BYTES+1)
        require(len(raw) == st.st_size, "profile length mismatch")
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate key")
        return obj
    doc = json.loads(raw, object_pairs_hook=unique)
    require(type(doc) is dict and doc.keys() == {"schema", "key", "current", "previous", "fingerprint"}
            and doc["schema"] == SCHEMA and doc["key"] == key and
            doc["fingerprint"] == fingerprint(doc), "wrong profile or digest")
    return doc


def _write(fd, key, current, previous):
    # One file holds both generations. Serialize writers on a *directory*
    # descriptor. Readers only see the previous or the complete new pair.
    doc = dict(schema=SCHEMA, key=key, current=current, previous=previous)
    doc["fingerprint"] = fingerprint(doc)
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(len(raw) <= MAX_BYTES, "oversized adaptive profile")
    tmp = ".adaptive-"+secrets.token_hex(16)
    out = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    try:
        with os.fdopen(out, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, key+".json", src_dir_fd=fd, dst_dir_fd=fd)
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=fd)
        except FileNotFoundError:
            pass
        raise
    os.fsync(fd)


def _qualify(row, limits, now):
    require(type(row) is dict and row.keys() == {"created", "ttl", "calls", "deadline_ns", "train_id",
            "holdout_id", "train", "holdout"} and all(integer(row[k], 1) for k in
            ("created", "ttl", "calls")) and row["ttl"] <= MAX_TTL and
            row["created"] <= now < row["created"] + row["ttl"] and
            limits["calls"] == row["calls"] and limits["deadline_ns"] == row["deadline_ns"] and
            (row["deadline_ns"] is None or integer(row["deadline_ns"], 1)), "profile expired or changed")
    require(valid_hash(row["train_id"]) and valid_hash(row["holdout_id"]) and
            row["train_id"] != row["holdout_id"], "separate holdout required")
    pair = None
    for name in ("train", "holdout"):
        samples = row[name]
        require(type(samples) is list and len(samples) == 2 and
                all(type(r) is dict and r.keys() == Candidate.__dataclass_fields__.keys()
                    for r in samples), "invalid candidates")
        base, alt = (Candidate(**r) for r in samples)
        require("duplex" not in (base.route, alt.route), "duplex needs measured totals")
        require(choose(base, [alt], mode="tune", **limits) is alt and alt.n >= 100,
                "unverified choice or insufficient samples")
        require(pair is None or pair == (base.route, alt.route), "routes differ on holdout")
        pair = base.route, alt.route
    return pair


def publish(root, key, baseline, candidates, *, train_id, holdout_id, holdout, calls, pinned_bytes,
            device_bytes, bar_bytes=0, mode="off", realtime=False, deadline_ns=None, ttl_s=3600):
    """Only commit a validated winner. Caller attests paired runs, outputs and provenance."""
    limits = dict(calls=calls, pinned_bytes=pinned_bytes, device_bytes=device_bytes,
                  bar_bytes=bar_bytes, deadline_ns=deadline_ns, realtime=realtime)
    winner = choose(baseline, candidates, mode=mode, **limits)
    if winner is baseline:
        return None
    require(valid_hash(key), "invalid key")
    now = int(time.time())
    try:
        require(type(holdout) in (list, tuple) and len(holdout) == 2 and
                all(type(c) is Candidate for c in holdout), "invalid holdout")
        row = dict(created=now, ttl=ttl_s, calls=calls, deadline_ns=deadline_ns, train_id=train_id,
                   holdout_id=holdout_id, train=[asdict(baseline), asdict(winner)],
                   holdout=[asdict(c) for c in holdout])
        _qualify(row, limits, now)
    except ValueError:
        return None
    _save_generation(root, key, row)
    return winner.route


def _save_generation(root, key, row):
    fd = _open_root(root)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            previous = _read(fd, key)["current"]
        except FileNotFoundError:
            previous = None
        _write(fd, key, row, previous)
    finally:
        os.close(fd)


def resolve(root, key, baseline, *, allowed, calls, pinned_bytes, device_bytes, bar_bytes=0,
            mode="off", realtime=False, deadline_ns=None):
    """Only for preparation. allowed contains *currently* checked, live safe routes."""
    if (mode != "apply" or realtime is not False or not valid_hash(key)
            or type(allowed) not in (list, tuple, set, frozenset) or len(allowed) > len(ROUTES)):
        return baseline
    try:
        fd = _open_root(root)
        try:
            current = _read(fd, key)["current"]
        finally:
            os.close(fd)
        limits = dict(calls=calls, pinned_bytes=pinned_bytes, device_bytes=device_bytes,
                      bar_bytes=bar_bytes, deadline_ns=deadline_ns)
        base, winner = _qualify(current, limits, int(time.time()))
        if base == baseline and winner in allowed and base in allowed:
            return winner
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError, RecursionError):
        pass
    return baseline


def rollback(root, key, *, mode="off"):
    """Restore the prior generation or disable the only one. Never revive expired scores."""
    if mode != "apply":
        return False
    fd = _open_root(root)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        doc = _read(fd, key)
        if doc["current"] is None:
            return False
        _write(fd, key, doc["previous"], None)
        return True
    finally:
        os.close(fd)


TOTAL_SCHEMA = "axon.adaptive.total.1"


def _total_key(key, state):
    require(valid_hash(key) and state in ("fresh", "new_shape", "reuse"), "invalid total key")
    return digest([TOTAL_SCHEMA, key, state])


# A bounded two-generation store. The field order belongs to TOTAL_SCHEMA.
# Keep the direct evidence and every safety check when compressing paired rows.
def _pack_total(run):
    return [run.total_ns, run.first_ns, run.warm_p50_ns, run.direct, *asdict(run.candidate).values()]


def _qualify_total(row, key, limits, now):
    require(type(row) is dict and row.keys() == {"schema", "key", "created", "ttl", "limits",
            "train", "holdout"} and row["schema"] == TOTAL_SCHEMA and row["key"] == key
            and valid_hash(key) and integer(row["created"], 1) and integer(row["ttl"], 1)
            and row["ttl"] <= MAX_TTL and row["created"] <= now < row["created"] + row["ttl"],
            "total profile expired or changed")
    request = row["limits"]
    require(type(request) is dict and request.keys() == {"state", "calls", "pinned_bytes",
            "device_bytes", "bar_bytes", "deadline_ns"} and request == limits and
            all(type(v) is type(limits[k]) for k, v in request.items()), "limits changed")
    state = request["state"]
    fields = Candidate.__dataclass_fields__

    def unpack(data, session):
        require(type(data) is list and len(data) == 4 + len(fields), "malformed evidence")
        c = Candidate(**dict(zip(fields, data[4:])))
        return TotalRun(c, data[0], data[1], key, session, state,
                        warm_p50_ns=data[2], direct=data[3])

    def pairs(rows, count):
        require(type(rows) is list and len(rows) <= count and
                all(type(p) is list and len(p) == 3 for p in rows), "invalid session count")
        return [(unpack(a, s), unpack(b, s)) for s, a, b in rows]

    train = pairs(row["train"], MAX_CANDIDATES)
    holdout = pairs(row["holdout"], 32)
    result = assess_total(train, holdout, key=key, mode="tune", **request)
    require(result.accepted, result.reason)
    return train[0][0].candidate.route, train[0][1].candidate.route


def publish_total(root, key, train, holdout, *, state, calls, pinned_bytes, device_bytes,
                  bar_bytes=0, mode="off", realtime=False, deadline_ns=None, ttl_s=3600):
    """Save paired, measured elapsed times for this workload and start state only."""
    limits = dict(state=state, calls=calls, pinned_bytes=pinned_bytes, device_bytes=device_bytes,
                  bar_bytes=bar_bytes, deadline_ns=deadline_ns)
    if (mode != "tune" or realtime is not False or not integer(ttl_s, 1) or ttl_s > MAX_TTL
            or type(train) not in (list, tuple) or type(holdout) not in (list, tuple)
            or len(train) > MAX_CANDIDATES or len(holdout) > 32):
        return None

    def freeze(rows):
        return tuple(tuple(p) if type(p) in (list, tuple) and len(p) == 2 else () for p in rows)

    train, holdout = freeze(train), freeze(holdout)
    if not assess_total(train, holdout, key=key, mode=mode, **limits).accepted:
        return None

    def pack(rows):
        return [[a.session, _pack_total(a), _pack_total(b)] for a, b in rows]

    now = int(time.time())
    row = dict(schema=TOTAL_SCHEMA, key=key, created=now, ttl=ttl_s, limits=limits,
               train=pack(train), holdout=pack(holdout))
    if len(json.dumps(row, separators=(",", ":"))) > (MAX_BYTES-512)//2:
        return None
    _, winner = _qualify_total(row, key, limits, now)
    _save_generation(root, _total_key(key, state), row)
    return winner


def resolve_total(root, key, baseline, *, allowed, state, calls, pinned_bytes, device_bytes,
                  bar_bytes=0, mode="off", realtime=False, deadline_ns=None):
    """Recheck all paired evidence and live route eligibility at preparation."""
    if (mode != "apply" or realtime is not False or type(allowed) not in
            (list, tuple, set, frozenset) or len(allowed) > len(ROUTES)):
        return baseline
    try:
        storage = _total_key(key, state)
        fd = _open_root(root)
        try:
            row = _read(fd, storage)["current"]
        finally:
            os.close(fd)
        limits = dict(state=state, calls=calls, pinned_bytes=pinned_bytes, device_bytes=device_bytes,
                      bar_bytes=bar_bytes, deadline_ns=deadline_ns)
        base, winner = _qualify_total(row, key, limits, int(time.time()))
        if base == baseline and base in allowed and winner in allowed:
            return winner
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError, RecursionError):
        pass
    return baseline


def rollback_total(root, key, state, *, mode="off"):
    """Restore the previous measured-total generation for one start state."""
    return mode == "apply" and rollback(root, _total_key(key, state), mode=mode)


def analyze(events, *, seen, dropped, transient=(), copy_ns=None):
    """Analyze a complete, serialized workload::write_json stream at a safe point.

    A homogeneous Session stream reports ordered deliveries including queue time.
    transient explicitly grants scratch eligibility to (id, generation) pairs.
    copy_ns maps exact (CUDA ordinal, dirty bytes) to measured transfer times.
    No allocations are rebound and no device work is submitted.
    """
    try:
        return _analyze(events, seen, dropped, transient, copy_ns)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("malformed workload event") from exc


def _inference_stream(events):
    previous_start = previous_end = misses = 0
    signature, elapsed = [], []
    for i, e in enumerate(events, 1):
        start, end, queue, deadline = (e[k] for k in ("begin_ns", "end_ns", "queue_ns", "deadline_ns"))
        rows, cols, device = (e[k] for k in ("rows", "columns", "device"))
        require(all(integer(e[k], 1) for k in ("kind", "sequence", "correlation", "op", "bits", "bytes"))
                and e["kind"] == 5 and e["sequence"] == e["correlation"] == i and e["op"] == 1
                and e["failed"] is False and all(integer(t) for t in (start, end, queue, deadline))
                and previous_start <= start-queue and start <= end and previous_end <= end,
                "failed or reordered inference delivery")
        require(integer(rows, 1) and integer(cols, 1) and rows*cols <= 2**28
                and e["bits"] == 32 and e["bytes"] == rows*cols*4
                and type(device) is int and -1 <= device <= 2**31-1, "invalid inference layout")
        previous_start, previous_end = start-queue, end
        signature.append([5, rows, cols, 32, device, deadline])
        elapsed.append(end-previous_start)
        misses += bool(deadline and elapsed[-1] >= deadline)
    return dict(graph=digest(signature), buffers=[], dependencies=[], reuse_distances=[],
                dirty=[], alias_hints=[], prefetch_hints=[], delivery_ns=elapsed, misses=misses)


def _analyze(events, seen, dropped, transient, copy_ns):
    require(integer(seen, 1) and seen <= MAX_EVENTS and integer(dropped) and not dropped
            and type(events) in (tuple, list) and len(events) == seen,
            "require one complete, bounded, unsampled producer stream")
    require(type(transient) in (list, tuple, set, frozenset) and len(transient) <= MAX_EVENTS and
            all(type(k) is tuple and len(k) == 2 and all(integer(v, 1) for v in k)
                for k in transient), "invalid scratch identities")
    scratch = set(transient)
    costs = {} if copy_ns is None else copy_ns
    require(type(costs) is dict and len(costs) <= MAX_EVENTS and all(
        type(k) is tuple and len(k) == 2 and integer(k[0]) and integer(k[1], 1) and integer(v, 1)
        for k, v in costs.items()), "invalid transfer costs")
    if events[0]["kind"] == 5:
        # Session traces are ordered at collection. Queued requests can overlap.
        # Opaque inference events grant no access to intermediate buffers.
        require(not scratch and not costs, "no inference scratch or prefetch hints")
        return _inference_stream(events)
    buffers, slots, generations = [], {}, {}
    edges, reuse, dirty, prefetch, signature = [], [], [], [], []
    writers, readers, patches = {}, {}, {}
    previous_end = cpu_span = 0

    def touch(space, ref, size, action, layout=None, *, touched=None):
        i, gen, v = (ref[k] for k in ("id", "generation", "version"))
        require(all(integer(a, 1) for a in (i, gen)) and integer(v, int(action != "acquire"))
                and integer(size, int(action != "release")), "invalid buffer identity or extent")
        key = (space, i, gen)
        if key not in slots:
            old = generations.get((space, i))
            require(old is None or (action == "acquire" and gen > old and
                    buffers[slots[space, i, old]]["release"]), "overlapping buffer generations")
            require(action != "release", "release before acquire")
            generations[space, i] = gen
            slots[key] = len(buffers)
            buffers.append(dict(space=space, id=i, generation=gen, version=v, size=size,
                                acquire=None, release=None, first=seq, last=seq, reads=0, writes=0,
                                first_ns=begin, last_ns=end, read_bytes=0, write_bytes=0,
                                scratch=space == "io" and (i, gen) in scratch, layout=None))
        b = slots[key]
        row = buffers[b]
        require(not row["release"] and (action == "release" or size == row["size"]),
                "buffer lifetime or extent mismatch")
        last, prior = row["last"], row["version"]
        if layout is not None:
            require(row["layout"] in (None, layout), "layout changed without new generation")
            row["layout"] = layout
        if action == "acquire":
            require(row["first"] == seq and not row["acquire"], "duplicate acquire")
            row["acquire"] = seq
        elif action == "release":
            require(row["acquire"] and prior == v, "unmatched release")
            row["release"] = seq
        elif action == "read":
            # An externally refreshed host input may have advanced by a version.
            if v != prior:
                require(space == "io" and not row["scratch"] and b not in writers and v == prior + 1,
                        "stale or skipped read version")
                readers.pop(b, None)
            if b in writers:
                edges.append((writers[b], seq, b, "RAW"))
            if row["reads"] and prior == v and b in readers:
                reuse.append((b, seq, seq-readers[b][-1]))
            readers.setdefault(b, []).append(seq)
            row["reads"] += 1
            row["read_bytes"] += size if touched is None else touched
        else:
            require((last == seq or last == row["acquire"]) and v == prior or v == prior+1,
                    "stale or skipped write version")
            if b in writers:
                edges.append((writers[b], seq, b, "WAW"))
            for r in readers.pop(b, ()):
                edges.append((r, seq, b, "WAR"))
            writers[b] = seq
            row["writes"] += 1
            row["write_bytes"] += size if touched is None else touched
        row.update(version=v, last=seq, last_ns=end)
        # Map stable dependency structure, never runtime address or clock values.
        signature[-1].append((b, action, v-prior, size, row["scratch"]))
        return b

    for seq, e in enumerate(events, 1):
        begin, end, kind = e["begin_ns"], e["end_ns"], e["kind"]
        require(integer(kind, 1) and kind <= 4 and integer(e["sequence"], 1) and
                e["sequence"] == seq and e["failed"] is False and integer(begin) and
                integer(end) and previous_end <= begin <= end and integer(e["op"]) and
                integer(e["deadline_ns"]), "failed, reordered or overlapping stream")
        previous_end = end
        signature.append([kind, e["op"], e["deadline_ns"]])
        if kind in (3, 4):
            touch("io", e["output"], e["bytes"], "acquire" if kind == 3 else "release")
            continue
        m, k, n, cpu, gpu, bits, dev = (e[f] for f in (
            "rows", "inner", "columns", "cpu_rows", "gpu_rows", "bits", "device"))
        require(all(integer(v, 1) for v in (m, k, n)) and integer(cpu) and integer(gpu)
                and cpu+gpu == m and integer(bits) and bits in (32, 64) and type(dev) is int
                and (integer(dev) if gpu else dev == -1), "invalid product")
        signature[-1].append([m, k, n, cpu, gpu, bits, dev])
        unit = bits//8
        weights = [(name, count) for name, count in (("cpu_weights", cpu), ("gpu_weights", gpu))
                   if count and (kind == 1 or e[name]["id"])]
        if kind == 2:
            require(len(weights) == 1, "ambiguous weight patch")
            name, count = weights[0]
            off, length = e["offset"], e["bytes"]
            require(integer(off) and integer(length, 1) and not (off % unit or length % unit)
                    and off+length <= count*k*unit, "invalid dirty range")
            b = touch(name, e[name], count*k*unit, "patch", (bits, count, k, dev), touched=length)
            dirty.append((seq, b, buffers[b]["version"], off, length))
            signature[-1].append([off, length])
            if name == "gpu_weights":
                # Several writes may coalesce in the existing Resident. Without
                # a measurement of those exact ranges skip the prefetch hint.
                patches[b] = (seq, cpu_span, length) if b not in patches else None
            continue
        # Count only complete, independent CPU products. Idle gaps and
        # unrelated GPU activity do not establish room for a prefetch.
        if not gpu:
            cpu_span += end-begin
        stride = e["stride"]
        require(integer(stride, n) and type(e["bound"]) is bool and
                e["input"]["id"] != e["output"]["id"], "invalid stride or alias")
        signature[-1].append([stride, e["bound"]])
        x = touch("io", e["input"], ((k-1)*stride+n)*unit, "read", (bits, k, n, stride), touched=k*n*unit)
        y = touch("io", e["output"], m*n*unit, "write", (bits, m, n, n))
        for b in (x, y):
            row = buffers[b]
            if row["scratch"]:
                require(row["acquire"] and row["writes"] and not e["bound"] and not gpu,
                        "scratch must be caller-owned, initialized and CPU-only")
        for name, count in weights:
            b = touch(name, e[name], count*k*unit, "read", (bits, count, k, dev))
            patch = patches.pop(b, None)
            if patch:
                after, ready, length = patch
                measured = costs.get((dev, length))
                if measured and seq > after+1 and cpu_span-ready >= measured:
                    prefetch.append(dict(buffer=b, version=buffers[b]["version"],
                                         after=after, before=seq, bytes=length, slack_ns=cpu_span-ready))
    require(all(not b["acquire"] or b["release"] for b in buffers), "incomplete lifetime")
    candidates = [(b, row) for b, row in enumerate(buffers) if row["scratch"]]
    require(len(candidates) == len(scratch), "unknown scratch")
    free, aliases = {}, []
    for b, row in candidates:
        require(row["release"] and row["writes"], "missing scratch lifetime")
        layout = row["layout"]
        old = free.get(layout)
        if old is not None and buffers[old]["release"] < row["acquire"]:
            aliases.append((old, b))
        free[layout] = b
    return dict(graph=digest(signature), buffers=buffers, dependencies=edges,
                reuse_distances=reuse, dirty=dirty, alias_hints=aliases, prefetch_hints=prefetch)


def cuda_key(rt, *, app, graph, dtype, shape, workload, calls, version=1,
             staged=None, graph_mode=None):
    """Bind a CUDA identity, optionally including the existing auto host-transfer decision."""
    import _axon_transfer as transfer
    require(not rt.realtime and rt.deadline_us is None, "CUDA tuning disabled for deadlines")
    data = transfer.environment(rt)
    gpu = data["gpu"]
    if staged is not None:
        # The caller has prepared a single staged slot with auto transfers.
        # Preserve the independent tile/boot checks of the existing policy.
        kw = dict(mode=graph_mode, slots=1, expected_calls=calls)
        k = transfer.key(rt, staged, **kw)
        transfer.check_key(k)
        require(k["shape"] == list(shape) and k["bits"] == (32 if dtype in ("f32", "float32") else 64),
                "different staged workload")
        route, tile, status = transfer.select(rt, staged, **kw)
        if status == "reviewed":
            transfer.check_candidate(k, route, tile)
        else:
            require(status in ("missing", "disabled", "unmatched") and (route, tile) == transfer.DEFAULT,
                    "invalid or stale host transfer")
        data = dict(data, transfer=[k, route, tile, status])
    else:
        require(graph_mode is None, "staged matrices required for transfer matching")
    return workload_key(app=app, graph=graph, dtype=dtype, shape=shape, workload=workload,
                        device=gpu["device_key"], driver=gpu["driver"], abi=digest(data),
                        topology=digest(data["topology"]), calls=calls, version=version)


@lru_cache(maxsize=1)
def _policy_id():
    return digest([sha256(Path(p).read_bytes()).hexdigest() for p in
                   (__file__, Path(__file__).with_name("axon_execution.py"))])


def matmul_key(rt, a, b, out, *, app, calls, version=1):
    """Exact prebound CPU product. No host addresses or array data are serialized."""
    import numpy as np
    from _axon_gpu import host_conditions
    from _axon_policy import _layout
    from _axon_transfer import extension_id, source_id

    require(rt.device == "cpu" and not rt.realtime and rt.deadline_us is None and
            rt.policy == "auto" and rt.profile_status == "disabled" and not
            (rt._only or rt._calibrate or rt._tune or rt._directory or rt._budgets[0]),
            "explicit untuned CPU plan required")
    require(all(type(x) is np.ndarray and x.ndim == 2 and x.dtype == a.dtype and
                min(x.shape) > 0 and x.flags.c_contiguous and x.flags.aligned for x in (a, b, out))
            and a.dtype in (np.float32, np.float64) and out.flags.writeable
            and a.shape[1] == b.shape[0] and out.shape == (a.shape[0], b.shape[1])
            and not np.shares_memory(a, out) and not np.shares_memory(b, out), "invalid binding")
    # Both CPU methods use AXON exclusively. Reuse the transfer policy's
    # cached immutable source and binary IDs. Re-read affinity on each lookup.
    hw = rt._hardware()
    device = hw["hardware_key"]
    if not device:
        # Linux Arm systems booting via ACPI can lack a device-tree identity.
        import axon
        from _axon_environment import get_environment
        device = get_environment(axon, np)["hardware_key"]
    env = (host_conditions(), extension_id(), source_id(), _policy_id(), rt._budgets, rt._limit,
           rt._cache_size, rt.pool is not None)
    return workload_key(app=app, graph=digest(["matmul", _layout(a, b, out), "fixed", "caller"]),
                        dtype="f32" if a.itemsize == 4 else "f64",
                        shape=(*a.shape, b.shape[1]), workload="cpu_matmul", device=device,
                        driver=os.uname().release, abi=digest(env), topology=digest(hw),
                        calls=calls, version=version)


def prepare_matmul(rt, a, b, out, *, app, calls, root, mode="off", version=1):
    """Resolve a reviewed direct/prepared CPU method once. Return the original AXON plan."""
    method = "auto"
    if mode == "apply" and not rt.realtime:
        try:
            key = matmul_key(rt, a, b, out, app=app, calls=calls, version=version)
            method = resolve(root, key, "cpu", allowed=("cpu", "direct", "prepared"), calls=calls,
                             pinned_bytes=0, device_bytes=0, mode=mode)
            if method == "cpu":
                method = "auto"
        except (AttributeError, KeyError, OSError, ValueError, TypeError, RuntimeError):
            pass
    return rt.prepare_matmul(a, b, out, expected_calls=calls, method=method)


def profile_matmul(rt, a, b, out, *, reference, app, calls, root, mode="off",
                   samples=256, version=1):
    """One explicit offline, paired CPU experiment. Never publishes or changes a live plan.

    Use a disjoint, finite output reference. Both methods overwrite out. A mismatch
    aborts the session. Run again on held-out data before calling publish().
    """
    if mode == "off":
        return None
    import numpy as np
    require(mode in ("observe", "tune") and integer(samples, 100) and samples <= MAX_EVENTS,
            "explicit mode and 100..4096 samples required")
    clock = time.perf_counter_ns
    start = clock()
    key = matmul_key(rt, a, b, out, app=app, calls=calls, version=version)
    if mode == "tune":
        # Charge the contender the actual next-run lookup cost. A profile can
        # be absent here. Its future file read is not a sampled hit in that case.
        resolve(root, key, "cpu", allowed=("cpu", "direct", "prepared"),
                calls=calls, pinned_bytes=0, device_bytes=0, mode="apply")
    lookup = clock()-start
    require(type(reference) is np.ndarray and reference.shape == out.shape and
            reference.dtype == out.dtype and not np.shares_memory(reference, out)
            and np.isfinite(reference).all(), "separate finite reference required")
    methods = {"cpu": "auto"}
    plans, setup = {}, {}

    def bind(route):
        begin = clock()
        plans[route] = rt.prepare_matmul(a, b, out, expected_calls=calls, method=methods[route])
        setup[route] = clock()-begin + (lookup if route != "cpu" else 0)
        out.fill(np.nan)
        require(plans[route].execute() is out and np.array_equal(out, reference),
                "warmup output mismatch")

    bind("cpu")
    alt = None
    if mode == "tune":
        alt = "prepared" if plans["cpu"].method == "direct" else "direct"
        methods[alt] = alt
        bind(alt)
    raw = {route: [] for route in plans}
    order = list(plans)
    for _ in range(samples):
        for route in order:
            plan = plans[route]
            begin = clock()
            actual = plan.execute()
            elapsed = clock()-begin
            require(actual is out and np.array_equal(actual, reference), "execution output mismatch")
            raw[route].append(elapsed)
        order.reverse()

    def row(route):
        ns = sorted(raw[route])
        return Candidate(route, setup[route], ns[(samples-1)//2], ns[(99*samples-1)//100],
                         samples, correct=True, ordered=True, available=True)

    return dict(key=key, run_id=digest([key, setup, raw]), lookup_ns=lookup, raw_ns=raw,
                baseline=row("cpu"), alternative=row(alt) if alt else None)


def observe_plan(plan, *, capacity=1024, sample_every=1, op=1):
    """Wrap an existing packed CPU W @ X plan. W must stay immutable and read-only.

    Each execute() starts a new input and output version. Call finish() at a
    safe point to obtain (seen, dropped, JSON Lines). No implicit I/O. A full
    ring drops later events. Each result stream has its own buffer namespace.
    """
    import axon
    require(all(type(n) is int and n > 0 for n in (capacity, sample_every, op)),
            "positive integer trace options required")
    return axon._observe_plan(plan, capacity, sample_every, op)


@dataclass(frozen=True, slots=True)
class Profiles:
    """Opt in at Runtime construction. Only fixed, caller-owned CPU products.

    Use a dedicated private directory. Files are inspected on construction
    and explicit reload only. Publish/rollback followed by reload changes
    future bindings. Existing plans keep their original method.
    """
    root: os.PathLike | str
    app: str
    version: int = 1

    def __post_init__(self):
        require(type(self.app) is str and 0 < len(self.app) <= 512 and
                self.app.strip().lower() not in ("", "unknown", "n/a", "none")
                and integer(self.version, 1), "invalid profile identity")
        object.__setattr__(self, "root", Path(self.root).absolute())


class _ProfileIndex:
    """Bounded, Runtime-local generation. Retain neither file data nor tensors."""
    __slots__ = ("config", "generation", "routes", "reason", "_memo", "_pid", "_requests")
    _invalid = (OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError,
                OverflowError, IndexError, ArithmeticError)

    def __init__(self, config, generation):
        from types import MappingProxyType
        self.config, self.generation = config, generation
        self._pid = os.getpid()
        self._memo = {}
        try:
            fd = _open_root(config.root)
            try:
                rows = self._scan(fd)
            finally:
                os.close(fd)
            self.reason = "loaded" if rows else "empty"
        except self._invalid:
            rows = {}
            self.reason = "unavailable"
        self.routes = MappingProxyType(rows)
        self._requests = frozenset((s, n) for _, s, n in rows)

    @staticmethod
    def _scan(fd):
        rows = {}
        now = int(time.time())
        # Bound the directory walk as well as the decoded payload. No blocking
        # lock on a publisher. Concurrent publication requires another reload.
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with os.scandir(fd) as entries:
            for count, entry in enumerate(entries, 1):
                require(count <= min(128, (2 << 20) // MAX_BYTES), "profile index limit")
                if not entry.name.endswith(".json"):
                    continue
                token = entry.name[:-5]
                row = _read(fd, token)["current"]
                if type(row) is not dict or row.get("schema") != TOTAL_SCHEMA:
                    continue
                request, key = row["limits"], row["key"]
                state, calls = request["state"], request["calls"]
                if state not in ("fresh", "new_shape") or any(
                        request[k] != 0 for k in ("pinned_bytes", "device_bytes", "bar_bytes")):
                    continue
                require(_total_key(key, state) == token, "misfiled profile")
                if integer(row["created"]) and integer(row["ttl"]) and now >= row["created"] + row["ttl"]:
                    continue
                limits = dict(state=state, calls=calls, pinned_bytes=0, device_bytes=0,
                              bar_bytes=0, deadline_ns=None)
                base, winner = _qualify_total(row, key, limits, now)
                if base == "cpu" and winner == ("prepared" if calls == 1 else "direct"):
                    rows[key, state, calls] = (row["created"], row["created"]+row["ttl"], winner)
        return rows

    def lookup(self, rt, a, b, out, calls, state):
        if not self.routes or os.getpid() != self._pid:
            return None
        import numpy as np
        # The descriptor digest deliberately omits addresses. Check the
        # binding contract even for repeated offsets and cached misses.
        if (rt.device != "cpu" or rt.realtime or rt.deadline_us is not None or
                rt.policy != "auto" or rt.profile_status != "disabled" or rt._only or
                rt._calibrate or rt._tune or rt._directory or rt._budgets[0] or
                a.ndim != 2 or b.ndim != 2 or out.ndim != 2 or not out.flags.writeable or
                not all(x.flags.c_contiguous and x.flags.aligned for x in (a, b, out)) or
                np.shares_memory(a, out) or np.shares_memory(b, out)):
            return None
        try:
            if (state, calls) not in self._requests:
                return None
            dynamic = (state, calls, rt._budgets, rt._limit, rt._cache_size, rt.pool is not None,
                       frozenset(os.sched_getaffinity(0)),
                       tuple(os.getenv(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                    "OPENBLAS_NUM_THREADS")),
                       tuple((x.shape, x.strides, x.dtype.str, x.__array_interface__["data"][0] % 64)
                             for x in (a, b, out)))
            item = self._memo.get(dynamic, False)
            if item is False:
                key = matmul_key(rt, a, b, out, app=self.config.app,
                                 version=self.config.version, calls=calls)
                if len(self._memo) >= 128:
                    self._memo.clear()
                item = self.routes.get((key, state, calls))
                self._memo[dynamic] = item
            if item and item[0] <= int(time.time()) < item[1]:
                return item[2]
        except self._invalid:
            pass
        return None
