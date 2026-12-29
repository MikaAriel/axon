# Latency under concurrent inference

[Recorded CPU runs and interpretation](latency-results/) · [AXON execution contract](../../docs/inference-latency.ko.md)

The [matrix runner](latency.py) exports a seeded FP32 `X @ W` with
`torch.export` and the AXIR writer. Each configuration runs in a fresh
[standalone C++ process](../../tools/infer_latency.cpp). The foreground
and background use distinct packed host inputs, separate outputs and the
same fixed model. Each successful call consumes the entire result as a
float64 sum. The runner checks the AXIR payload hash, the requested
execution path, output checksums and both final output arrays against the
eager CPU reference with `atol=2e-5` and `rtol=1e-4`.

This microbenchmark is closed loop. It offers new foreground work as
capacity returns. For deadlines measured from every scheduled arrival,
including offers made while all slots are occupied, use the separate
[fixed-arrival Session qualification](arrivals.md).

## Reproduce

Use the [CPU build and Python dependencies](README.md). Select three idle
logical CPUs in the current process affinity mask and set `CPUS` to their
comma-separated IDs. Use separate physical cores where available. Keep
the same CPU allocation, kernel, build, workload shape and process
priority across comparisons.

```sh
cmake --build build --target axon_infer_latency --parallel 2
taskset -c "$CPUS" python3 -B benchmarks/inference/test_latency.py \
  --binary build/axon_infer_latency
taskset -c "$CPUS" python3 -B benchmarks/inference/latency.py \
  --binary build/axon_infer_latency --device cpu --rows 8 --width 64 \
  --deadline-ns 100000 --warmup 50 --samples 2000 > latency.json
```

The CLI also accepts existing compatible AXIR and packed FP32 files.
Choose new output filenames. The mixed mode takes a second input/output
pair. For a direct foreground call omit `--service` and `--queue`.

```sh
taskset -c "$CPUS" build/axon_infer_latency model.axir x.f32 y.f32 \
  --service --queue 4 --deadline-ns 100000 --mixed other.f32 bulk.f32 \
  --samples 2000 --warmup 50 --device -1
```

The producer, service worker and bulk caller pin to the first, second and
third allowed CPU respectively. Missing CPUs cause sharing with the last
available CPU. A producer sharing its worker's CPU sleeps briefly on an
empty poll. Otherwise it yields. The worker uses normal scheduling without
memory locking. The benchmark sets no real-time priority or isolation
outside its own process. Record external contention and pinning separately.

## Cases

Each row names its baseline. Each child changes one field in the requested
plan. `--cases` selects distinct rows in the specified order. Include the
corresponding baseline rows when comparing results.

| Cases | Change |
| --- | --- |
| `cpu`, `service` | Direct execution and a bounded single-worker service with one outstanding ticket. In CUDA mode `service` uses the CUDA lanes baseline. |
| `direct_unlimited`, `service_unlimited` | A second lane submits a new request immediately after each previous result is consumed. |
| `service_bounded` | Pace the background caller using `--background-period-ns` (default 20,000). Longer calls reduce the actual rate. |
| `queue` | Raise the closed-loop service window and slot capacity to `--queue` (default 4) under unlimited background load. |
| `deadline` | Halve the service deadline under unlimited background load. |
| `admission` | Use the larger queue with a per-ticket service estimate of one third of the original deadline, rounded down to at least 1 ns. |

CUDA runs require a compatible CUDA operator build. Set
`CUDA_VISIBLE_DEVICES` to the full UUID of a single idle GPU reserved for
testing, pass `--device cuda` and select the CUDA binary. Check reservations
and free memory first. The harness only checks UUID syntax. The CPU
control remains in the matrix. The CUDA foreground and background bind
to the same visible device. For separate per-process VRAM diagnostics use
[`--sample-vram`](README.md#optional-process-vram-sampling).

| Additional CUDA cases | Change |
| --- | --- |
| `chain`, `chain_service`, `replay`, `lt` | Standalone operator chain and separate service, CUDA Graph replay and cuBLASLt alternatives. |
| `lt_slot`, `lt_zero` | Request Lt heuristic 1 or a zero-MiB workspace limit independently. Check actual algorithm metadata. |
| `lanes` | Standalone CUDA ArrayPlan. This is the control for lane isolation and concurrent load. |
| `solo_green`, `service_green`, `green` | Require SM partitions for the direct, service and mixed service paths. `--latency-sms` defaults to a minimum of 8. Inspect actual rounded SM allocations. |
| `chunk`, `credit`, `green_chunk`, `green_credit` | Enable background copy chunking, then raise `--chunks-per-wait` from 1 to 2. Default chunk size is 512 bytes. Test both shared and partitioned execution. |
| `latency_poll`, `bulk_poll` | Set the respective event poll budget to 64. Inspect the effective budgets because a build may already use that value. |

## Reading a result

- `prepare_ns` includes model load and optional service construction.
  The measured window follows the warmup. Foreground latency starts
  before submission and ends after consuming a successful result. The
  harness drains every admitted ticket in order, keeping its result lease
  until consumption and output capture finish.
- `delivered_ns` covers successful results, including late deliveries.
  `decision_ns` also includes errors and rejected attempts. `queue_ns` and
  `service_ns` cover collected worker tickets. Each distribution reports
  nearest-rank p50, p95, p99, `p999` (p99.9) and maximum. A missing
  population is null. Use thousands of samples for tail analysis. Small
  smoke runs only check behavior.
- `offered` counts all attempts. `submitted` counts admitted work.
  `completed` counts delivered results. A missing result or completion
  observed at or beyond its deadline counts toward `deadline_misses`.
  The denominator of `miss_rate` is `offered`. Inspect `denied`, `busy`,
  `expired`, `worker_late`, `uncertain` and `failed` separately. Worker
  lateness can overlap observation misses. A fast refusal contributes no
  successful throughput.
- Rates use the foreground wall interval including drain and loop
  bookkeeping. Background progress counts completions observed across
  that interval. The background completes one request before foreground
  warmup. Only one background request can be outstanding. `rss_kib` is
  Linux process VmHWM. `reserved_bytes` covers service storage only.
- An `ok` status means the measurement passed consistency checks. It permits
  deadline misses. An unavailable or inconsistent configuration produces
  an error and a nonzero harness exit. Missing output, no observed
  background progress, uncertain completion or failed execution cannot
  qualify. No result establishes a hard real-time guarantee.
