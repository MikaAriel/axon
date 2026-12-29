# Fixed arrivals and burst qualification

[Session implementation](https://github.com/MikaAriel/axon/commit/9edfdc4b7581485f7ab5e0de31d6b388e10db5a3) · [Runner](arrivals.py) · [1 ms results](arrivals-1ms.json) · [10 ms results](arrivals-10ms.json)

Use this test when production has an independent request clock. The
[closed-loop microbenchmark](latency.md) and [original Session measurements](session.md)
remain available for service times under their original conditions.

See the [CPU, SM86 and SM120 matrix](arrivals-gpu.md) for a separate
physical test with required GPU partitions.

## Reproduce

Use the [portable CPU build](README.md#reproduce-on-cpu) and select three
available cores in the allowed CPU mask. The runner disables CUDA. Each
invocation exports a seeded FP32 product of an 8 × 64 input and fixed
64 × 64 weights. Every load case starts a fresh native process.

```sh
for us in 1000 10000; do
  taskset -c "$CPUS" nice -n 10 python3 -B benchmarks/inference/arrivals.py \
    --binary build/sdk-test/prefix/bin/axon_infer_session \
    --samples 128 --deadline-us "$us" > "arrivals-$us.json"
done
```

For one model and request, the following example runs two foreground
requests every 2 ms and one background request every 1 ms. Use a new
output path. The background lane currently requires a standalone
`X @ W` model.

```sh
axon_infer_session model.axir input.f32 result.f32 \
  --mode strict --deadline-us 1000 --period-us 2000 --concurrency 2 \
  --burst 2 --samples 128 --repeats 2 --async \
  --background-period-us 1000 --min-background-per-second 500
```

## Accounting and selection

* Both a deadline and a period enable qualification. One producer offers
  N individual requests, including a partial last burst. The release of
  request i is the common steady-clock epoch plus `floor(i / burst) × period`.
  The horizon H is `ceil(N / burst) × period`. Each foreground deadline is
  relative to its scheduled release. Producer delay, queuing, execution,
  output copying and consumption of every value in an FP64 sum count.
  Full elementwise verification follows the sum.
* All candidates share immutable offset arrays. A separate background
  caller uses the same epoch and fixed releases below H. The runner
  verifies SHA-256 of the two offset lists, each encoded as decimal
  nanoseconds with one newline per entry. The same foreground input and
  a deterministic second background input are used in every replay.
* Due offers have priority over collection. Every scheduled foreground
  arrival either gets one immediate attempt or is counted as skipped if
  the producer has already reached its deadline. Outstanding tickets still
  consume a slot until collected. All accepted requests are drained.
  A synchronous background caller skips releases that have already
  reached the next release or horizon. Future releases never move.
* The accounting identity for each lane is
  `offered = busy + denied + skipped + expired + uncertain + errors + delivered`.
  Busy means no usable slot. Denied includes a failed admission estimate.
  Expiry covers submission or a worker that expired before execution.
  Uncertain delivery takes precedence over a value or error.
  `delivered = on_time + late`. Foreground misses are
  `offered − on_time`. A completion at the deadline is late.
* `producer_late` counts positive dispatch lag, even a few nanoseconds.
  `max_producer_lag_ns` reports the largest lag. `worker_late` is an
  overlapping execution indicator. Neither adds a second miss.
  Latency quantiles describe known delivered values, including late
  values. Zero quantiles when nothing arrived successfully mean no
  latency observations. The compact reports omit zero loss counters
  and p99.9 below 1,000 deliveries.
* Offered and delivered rates use the same denominator H in seconds.
  Only results consumed strictly before the end of H contribute to
  `within_window` and delivered throughput. A late background result
  may still count inside H. The minimum is checked with integer counts
  before rate display rounding. Without an explicit minimum all
  background arrivals must be delivered inside H. A foreground request
  may finish after H but before its own deadline when the deadline
  exceeds the period.
* Each candidate has two tuning rounds, then independent checks on
  newly prepared engines with reversed order on alternate passes.
  Strict admission reserves the maximum observed tuning latency per
  outstanding ticket including the new one. Late tuning observations
  can therefore close admission. This estimate stays frozen for all
  checks and serving. Failed windows cannot be replaced by retries.
  These are repeated timing windows on the same offered workload.
* Every tuning and validation window must meet the configured p99,
  zero foreground misses and background floor, with no background
  errors or uncertain outcomes. The planner ranks remaining candidates
  using tuning measurements and confirms the resulting plan on the
  actual serving engine. A failed confirmation eliminates that candidate.
  A profile hit still replays all candidates. Without a passing route,
  the CLI returns 2 and emits `qualified=false` with diagnostics,
  leaving the requested output and trace absent. The benchmark keeps
  these cases in the report. Invocation or verification errors fail
  the benchmark.
* A successful CLI also executes one separate request after the test
  background caller stops. Its delivery and deadline flags are separate
  from qualification. The runner compares its full output with the
  eager reference. A positive qualification applies only to the tested
  windows. It does not establish sustained throughput, WCET or hard RT.

## Recorded CPU observations

One pass on a shared x86-64 Linux host, portable Release SDK, three-core
affinity mask, normal scheduling at nice 10. Other processes and builds
could use these cores. Both runs used a 2 ms foreground period, at most
two outstanding tickets, eight warmups, 128 arrivals per window and two
validation repeats. Mixed cases offered 1,000 background requests/s and
required 500/s. The table gives **misses out of 128** in the two independent
checks for each queue depth. The last column includes the subsequent
serving confirmation.

| Deadline | Burst | Load | One slot | Two slots | Qualified route |
| --- | ---: | --- | --- | --- | --- |
| 1 ms | 1 | solo | 128, 128 | 17, 0 | none |
| 1 ms | 1 | mixed | 3, 5 | 0, 38 | none |
| 1 ms | 2 | solo | 64, 64 | 106, 66 | none |
| 1 ms | 2 | mixed | 65, 65 | 1, 13 | none |
| 1 ms | 3 | solo | 85, 85 | 42, 42 | none |
| 1 ms | 3 | mixed | 86, 85 | 42, 42 | none |
| 10 ms | 1 | solo | 128, 128 | 8, 0 | none |
| 10 ms | 1 | mixed | 0, 0 | 0, 0 | cpu-q1 |
| 10 ms | 2 | solo | 64, 64 | 0, 0 | cpu-q2 |
| 10 ms | 2 | mixed | 64, 64 | 0, 0 | cpu-q2 |
| 10 ms | 3 | solo | 85, 85 | 42, 42 | none |
| 10 ms | 3 | mixed | 85, 85 | 42, 42 | none |

The two-slot 1 ms solo burst of two passed both tuning windows. In the
first check, 22 delivered values had p99 234.626 µs, yet 106 requests
were denied. The next check had 65 denials and one late delivery. For
bursts of three, each two-slot validation lost 42 of the 128 offers to
full slots. The last two requests formed a partial burst.

At 10 ms with one foreground arrival per period and mixed load, both
depths passed both checks. The two-slot serving confirmation missed
22 arrivals, so the one-slot engine was verified and selected. Its
confirmation delivered 253 of 256 background offers within 256 ms
(988.28/s). The mixed burst of two delivered 128 of 128 in 128 ms
(1,000/s), with foreground p99 357.241 µs and maximum 361.362 µs.
All three post-qualification outputs matched eager within 7.16 × 10⁻⁷
maximum absolute error. These observations include scheduler variation.
They do not demonstrate a speedup from contention. No physical GPU ran.
