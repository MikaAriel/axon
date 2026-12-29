# Fresh-process CPU and Session comparisons

[Native runner](../../tools/infer_total.cpp) · [Paired comparison](../../python/axon_session_total.py) · [CPU observations](total-20261229.csv) · [Fixed arrivals](arrivals-20261229.json)

## Run an experiment

Build the [inference SDK](../../docs/inference.md) and use its Python helper and native runner together. The helper requires Python 3.10 or later. Fixture generation uses NumPy. The serving engine runs without Python.

```sh
cmake --preset inference
cmake --build --preset inference
cmake --install build/inference --component sdk
sdk="$PWD/build/inference/sdk"
export PYTHONPATH="$sdk/share/axon"
work=$(mktemp -d)
PYTHONPATH="benchmarks/inference:$PYTHONPATH" python3 -B - "$work" <<'PY'
from pathlib import Path
import sys
from cpu_tiles import fixture
fixture(Path(sys.argv[1]), 515)
PY
python3 -B -m axon_session_total "$work/model.axir" \
  --binary "$sdk/bin/axon_infer_total" --calls 1024 --samples 8 \
  --baseline cpu --candidate session --cpu-threads 2 \
  --seed 74193 --contention shared-vm > "$work/selection.json"
```

An exit code of 2 means the comparison completed and the policy declined the proposal. Inspect `holdout`, `assessment`, `decision` and `rows`. Code 1 indicates invalid configuration or a failed measurement. Use the following command to compare a fixed plan.

```sh
python3 -B -m axon_session_total "$work/model.axir" \
  --binary "$sdk/bin/axon_infer_total" --calls 1024 \
  --baseline cpu-fused --candidate cpu-tile --tile-rows 256 --cpu-threads 2 \
  --seed 9921 --contention shared-vm > "$work/fixed.json"
```

`--profiles DIR` opts into [adaptive total receipts](../../python/axon_adaptive.py) in an existing private directory. A successful comparison calls `publish_total` and checks `resolve_total`. The receipt applies only to this synthetic process comparison. It never enables a serving plan, writes a native shortlist or changes the device on an existing plan. Published data is insufficient to recreate private receipts.

Use `--cuda-idle` only for `--candidate session` with a reserved, idle GPU exposed by full UUID. The native Session checks the device in each new process. The helper requires a measured CUDA competitor. A CPU win remains possible. The configured pinned and device ceilings bound the search and are recorded as budgets. The runner does not measure physical VRAM peaks or isolate GPU kernels, PCIe traffic or external contention. Only host-to-host FP32 inference is compared here.

## Measurement and veto rules

- Fix the baseline, candidate, call count N, sample count, thread cap and contention label before starting. One proposal pair precedes 6 to 32 independent holdout pairs, with an even count and alternating order. Every row starts a fresh process. Paired processes use identical synthetic inputs. Each pair gets a new MT19937 seed. The two inputs alternate and are separate from Session calibration.
- The clock starts immediately before `Engine::load` or `Session::prepare`. Setup includes output allocation, two output snapshots and all search, warmup and qualification work. Time ends after consuming result N. Process launch, probing the input dimensions, input generation and subsequent checks against a separate unfused CPU engine are excluded. The OS file cache can remain warm.
- The timed consumer saves the first two outputs, checks all subsequent elements against their matching snapshot and sums each full result in FP64. Outside this interval both snapshots must be finite and match the CPU reference within `1e-5 + 1e-4 * abs(reference)`. This comparison checks consistency with AXON's control. The [fixture](cpu_tiles.py) provides a separate NumPy oracle for its original example.
- Percentiles cover all N calls. Warm percentiles exclude the first. `total_ns` is one wall interval. Process CPU time, context switches and page faults bracket that interval. Linux VmHWM is read before reference evaluation. Missing VmHWM is zero. The trace capacity bounds N to 2–4,096.
- `assess_total` checks the proposal and every holdout pair, including eligibility, observed p50 and p99, amortized cost, strictly lower total time and at least 100 holdout requests per policy. Median paired total ratio must be at most 0.90. The adapter also vetoes a changing selected plan and any worse holdout warm p99. Run independent experiments under other boots and loads before assuming portability.

## CPU observations on 2026-12-29

Linux x86-64 shared VM, AVX2/FMA, Release, built-in CPU kernels, two allowed logical CPUs, nice 16. No exclusive reservation or scheduler change. The comparison used the 515 × 48 residual model with a 64-column hidden layer and LayerNorm. The AXIR payload digest was `fe53077c3236b9da4f99d9fd3140e56c6698cb20770e443c14fb5322b6b50efd`. The measured native executable SHA-256 was `adc4f2474fc76d7d6b5257c6bc833fc94ccbdcb08400caa29d383282919bec7d`. No physical GPU was tested.

Each row shows medians across six held-out processes per policy. The ratio is the median of the six paired ratios. Trials 1–5 started at seed 74193. Trials 6–7 were follow-up measurements starting at seed 9921. Session used a two-thread cap. Fixed tiles used 256 rows. The 98 process rows include the seven proposal pairs. All outputs matched the unfused control.

| Case | Baseline | Candidate | N | Baseline ms | Candidate ms | Ratio | Total wins | Decision |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | CPU | Session, 8 samples | 128 | 66.19 | 162.77 | 2.4457 | 0/6 | Route changed |
| 2 | CPU | Session, 8 samples | 1,024 | 518.83 | 398.98 | 0.7342 | 6/6 | Route changed |
| 3 | CPU | Session, 128 samples | 1,024 | 511.95 | 921.67 | 1.7925 | 0/6 | Route changed |
| 4 | Fused CPU | Session, 8 samples | 1,024 | 383.65 | 392.70 | 1.0432 | 2/6 | Route changed |
| 5 | Fused CPU | Tile, 1 thread | 1,024 | 377.96 | 369.88 | 0.9877 | 4/6 | Total regression |
| 6 | Fused CPU | Tile, 2 threads | 1,024 | 375.65 | 259.98 | 0.6975 | 6/6 | Passed |
| 7 | Fused CPU | Tile, 2 threads | 4,096 | 1,454.92 | 991.98 | 0.6792 | 6/6 | Proposal p99 regression |

Case 6 had a higher single worst observation (1.415 ms versus 0.646 ms) despite lower median p99 (354.2 µs versus 461.0 µs). Case 7 failed the proposal p99 check (435.134 µs versus 395.400 µs) despite six faster holdout totals. No general latency or throughput guarantee follows. Recompute medians and wins with `python3 -B benchmarks/inference/verify_total.py`. The CSV omits machine identifiers, private workload keys and local paths.

### A separate scheduled workload

`python3 -B benchmarks/inference/arrivals.py --binary "$sdk/bin/axon_infer_session" --samples 128` runs [six CPU schedules](arrivals-20261229.json) on the 8 × 64 GEMM fixture. The deadline was 1 ms, period 2 ms, queue capacity at most two and mixed background floor 500/s. Two schedules passed. Burst 1 alone delivered 128/128 on time at p99 224.038 µs. Mixed burst 2 delivered 128/128 on time at p99 160.823 µs and 1,000/1,000 offered background requests per second. The other two-slot checks skipped seven scheduled arrivals in mixed burst 1 and two in solo burst 2. Both burst 3 schedules encountered 42 full slots per 128 requests in each two-slot window. All failed conditions stayed unqualified. These are separate time windows on a shared host. They do not establish a benefit from contention or a worst-case execution bound.
