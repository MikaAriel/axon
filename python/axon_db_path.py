"""Verify synthetic axon_db_path_profile JSONL without connecting to a database.

Checks the ledger and recomputes distributions. The native producer validates
inputs and outputs. Summary verification alone cannot qualify a deployment.
"""
import argparse
from array import array
from collections import Counter
import gzip
import json
from pathlib import Path


SCHEDULE = ("driver", "rows", "offered", "period_ns", "deadline_ns", "burst", "slots",
            "interval_ns", "background_offered", "background_period_ns")
STAGES = ("queue_ns", "pool_wait_ns", "connect_ns", "reset_ns", "query_ns", "read_ns",
          "decode_ns", "infer_ns", "record_ns", "consume_ns", "ack_ns")
COUNTS = ("queries", "read_queries", "input_bytes", "output_bytes")
STATES = ("consumed", "busy", "expired", "cancelled", "rejected", "uncertain",
          "error", "stale", "invalid", "conflict", "duplicate")
ROUTES = ("connect", "checkout", "keys", "range", "prepared", "direct", "delta")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def _invalid(_):
    raise ValueError("non-finite JSON number")


def _number(obj, key, low=0):
    x = obj.get(key)
    _check(type(x) is int and low <= x < 2**64, f"invalid {key}")
    return x


def _distribution(samples):
    ordered = sorted(samples)
    n = len(ordered)
    ranks = {"p50": 500, "p95": 950, "p99": 990, "p999": 999, "max": 1000}
    return {key: ordered[(n * per_mille + 999) // 1000 - 1] if n else 0
            for key, per_mille in ranks.items()}


class _Run:
    def __init__(self, start):
        self.start = start
        _check(start.get("driver") in ("sqlite", "postgresql"), "unsupported driver")
        _check(start.get("route") in ROUTES, "unsupported route")
        for field in SCHEDULE[1:]:
            _number(start, field, 0 if field in ("background_offered", "background_period_ns") else 1)
        _number(start, "prepare_ns")
        windows = (start["offered"] + start["burst"] - 1) // start["burst"]
        _check(start["interval_ns"] == windows * start["period_ns"], "invalid schedule interval")
        period = start["background_period_ns"]
        expected = (start["interval_ns"] + period - 1) // period if period else 0
        _check(start["background_offered"] == expected, "invalid background schedule")
        self.samples = {k: array("Q") for k in (*STAGES, *COUNTS, "e2e_ns", "producer_ns")}
        self.states = Counter()
        self.sessions = set()
        self.late = self.late_consumed = self.unacked = 0

    def cycle(self, row):
        start = self.start
        i = _number(row, "i")
        _check(i == len(self.samples["producer_ns"]) and i < start["offered"],
               "missing, reordered or duplicate arrival")
        _check(_number(row, "arrival_ns") == (i // start["burst"]) * start["period_ns"],
               "incorrect absolute arrival")
        e2e = _number(row, "e2e_ns")
        producer = _number(row, "producer_ns")
        _check(producer <= e2e, "producer later than completion")
        _check(row.get("late") is (e2e >= start["deadline_ns"]), "wrong deadline classification")
        _check(type(row.get("committed")) is bool and type(row.get("ack")) is bool and
               (not row["ack"] or row["committed"]), "invalid commit or ack state")
        state = row.get("state")
        _check(state in STATES, "unknown terminal state")
        for key in STAGES:
            _check(_number(row, key) <= e2e, f"{key} exceeds elapsed time")
        for key in COUNTS:
            _number(row, key)
        _check(row["read_queries"] <= row["queries"], "invalid query counters")
        seq = _number(row, "session_sequence")
        if state == "duplicate":
            _check(row["ack"], "duplicate without prior acknowledgment")
        if state == "busy":
            _check(not (seq or row["queries"] or row["committed"]), "busy slot reports work")
        if seq:
            _check(seq not in self.sessions, "duplicate session sequence")
            self.sessions.add(seq)
        self.samples["producer_ns"].append(producer)
        self.states[state] += 1
        self.late += row["late"]
        self.unacked += row["committed"] and not row["ack"]
        if state != "consumed":
            return
        _check(row["ack"] and e2e and seq, "incomplete consumption evidence")
        # The native fixture is a fixed four-column FP32 ReLU.
        _check(row["input_bytes"] == row["output_bytes"] == 16 * start["rows"],
               "unexpected fixture input or output size")
        reads = row["read_queries"]
        expected = {"keys": (start["rows"],), "delta": (0, 1)}.get(start["route"], (1,))
        _check(reads in expected and row["queries"] == reads + 3, "unexpected query count")
        self.late_consumed += row["late"]
        for key in STAGES + COUNTS + ("e2e_ns",):
            self.samples[key].append(row[key])

    def finish(self, summary, floor, details):
        s = self.start
        _check(len(self.samples["producer_ns"]) == s["offered"], "missing scheduled arrivals")
        _check(summary.get("verified") is True, "native correctness check failed")
        delivered = self.states["consumed"] - self.late_consumed
        _check(_number(summary, "delivered") == delivered, "inconsistent delivered count")
        bg = _number(summary, "background_delivered")
        _check(bg <= s["background_offered"], "background overdelivery")
        _check(bg * 10**9 >= floor * s["interval_ns"], "background delivery below floor")
        latency = {key + "_ns": value for key, value in _distribution(self.samples["e2e_ns"]).items()}
        for key, value in latency.items():
            _check(_number(summary, key) == value, f"inconsistent {key}")
        rates = {name + "_per_s": n * 10**9 / s["interval_ns"] for name, n in (
            ("offered", s["offered"]), ("delivered", delivered),
            ("background_offered", s["background_offered"]), ("background_delivered", bg))}
        result = dict(run=s["run"], driver=s["driver"], route=s["route"], offered=s["offered"],
                      delivered=delivered, misses=s["offered"] - delivered,
                      late=self.late, late_consumed=self.late_consumed, committed_unacked=self.unacked,
                      states=dict(self.states), prepare_ns=s["prepare_ns"],
                      background_offered=s["background_offered"], background_delivered=bg,
                      **latency, **rates)
        if details:
            result["schedule"] = {k: s[k] for k in SCHEDULE}
            # Producer lateness spans all arrivals. Stage samples span consumed
            # requests (including late) and include zero for an unused stage.
            result["distributions"] = {k: dict(n=len(v), total=sum(v), **_distribution(v))
                                       for k, v in self.samples.items()}
        return result


def _read(path, floor, details):
    active = None
    seen = set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line, object_pairs_hook=_unique, parse_constant=_invalid)
                _check(type(row) is dict, "expected a JSON object")
                kind = row.get("kind")
                if kind in ("plan", "recommend"):
                    continue
                run = _number(row, "run")
                if kind == "start":
                    _check(active is None and run not in seen, "overlapping or duplicate run")
                    seen.add(run)
                    active = _Run(row)
                else:
                    _check(active is not None and active.start["run"] == run, "unexpected run")
                    if kind == "cycle":
                        active.cycle(row)
                    else:
                        _check(kind == "summary", "unknown record kind")
                        yield active.start, active.finish(row, floor, details)
                        active = None
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path.name} line {line_no} - {exc}") from exc
    _check(seen and active is None, "empty or incomplete run file")


def verify(paths, *, paired=False, details=False, min_background_per_second=0):
    """Return verified summaries in input order. Pairing can cross file boundaries."""
    _check(type(min_background_per_second) is int and min_background_per_second >= 0,
           "invalid background floor")
    results = []
    first = None
    for source, path in enumerate(paths):
        for start, result in _read(Path(path), min_background_per_second, details):
            if paired:
                if first is None:
                    first = start
                else:
                    _check(start["route"] != first["route"] and
                           all(start[k] == first[k] for k in SCHEDULE), "mismatched paired runs")
                    first = None
            results.append(dict(source=source, **result))
    _check(first is None and results, "unpaired or missing run")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify"])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--paired", action="store_true", help="check adjacent runs for a common schedule")
    parser.add_argument("--details", action="store_true", help="include stage and query distributions")
    parser.add_argument("--min-background-per-second", type=int, default=0)
    args = parser.parse_args()
    try:
        results = verify(args.files, paired=args.paired, details=args.details,
                         min_background_per_second=args.min_background_per_second)
    except (ValueError, OSError, EOFError) as exc:
        parser.error(str(exc))
    for row in results:
        print(json.dumps(row, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
