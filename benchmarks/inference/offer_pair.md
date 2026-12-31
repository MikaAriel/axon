# One-slot paired arrival diagnostic

[offer_pair.py](offer_pair.py) measures two synchronous Python callers using
the same 8 × 64 FP32 residual MLP. One calls PyTorch eager with inference mode.
The other uses [a benchmark bridge](metal_bridge.py) to a prepared native AXON
`Engine`. Both include the Python call, host input, any device transfers, a
complete host FP64 reduction and a checksum check. Startup, conversion and
warmup are outside the window. This diagnostic has no admission policy, queue
or automatic tuning. For AXON Session qualification use [arrivals](arrivals.md).

## Run

Build with `AXON_WITH_INFERENCE=ON` and `AXON_BENCH_METAL=ON`, including
the `axon_metal_bridge` target. Use the CUDA build with CUDA operations for
device tests. The runner needs Python 3.11+, NumPy and PyTorch with torch.export.
From the repository root on Linux, choose an allowed processor set and use
the same resources for both callers.

```sh
export PYTHONPATH=python OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B benchmarks/inference/offer_pair_test.py
python3 -B benchmarks/inference/offer_pair.py \
  --bridge build/libaxon_metal_bridge.so --device cpu > host.json
python3 -B benchmarks/inference/offer_pair_verify.py host.json > host-summary.json
```

For an authorized, unreserved, idle device, including a display check, run

```sh
export AXON_TEST_CUDA=1 CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?set a full idle GPU UUID}"
python3 -B benchmarks/inference/offer_pair.py \
  --bridge build/libaxon_metal_bridge.so --device cuda > gpu.json
python3 -B benchmarks/inference/offer_pair_verify.py gpu.json > gpu-summary.json
```

A second invocation with `--replay` measures AXON graph replay against the
same eager baseline. Label this variant separately. NVML checks do not
establish permission or reserve a GPU. An occupancy conflict, transfer
error or invalid response invalidates the run. Do not pool partial reports.

## Interpretation

- Each of twelve cases uses 48 absolute release groups, 3 paired rounds
  and 50 warmups per window by default. Order alternates by case and round.
  The two engines share a process, warmed model artifacts and 32 synthetic
  inputs. Full tensors are checked against the eager CPU reference before
  timing, including an A→B→A replay. Every measured call consumes and checks
  its entire output reduction. Reported input and model hashes bind the run.
- Release groups repeat every 1 or 10 ms. Each group offers 1, 2 or 4
  simultaneous requests. Each deadline is one period from the scheduled
  release. Neither caller can accept two simultaneous requests into one
  slot. At burst size 4 even an ideal caller caps out at 25% on time.
  Trace hashes use ordered little-endian uint64 (offset in ns, input index)
  pairs. No new release is scheduled relative to an actual finish.
- For each offer, an earlier accepted job still holding the slot at release
  means busy. An idle slot observed at or after the deadline means expired.
  A result consumed at or after its deadline is late. All three contribute
  to misses. Each outcome hash encodes one byte per scheduled offer in
  order (busy 1, expired 2, late 3, on time 4). Producer lag includes time
  the synchronous caller spent on previous work and CPU scheduling delays.
  Small wake-up delays also count as producer lateness.
- Latency quantiles measure scheduled arrival through consumption among
  completed offers only. The denominator for on-time fraction is *all*
  offers. Rates count only completions within the fixed horizon. No result
  here establishes hard real-time bounds. The summary uses the median of
  the per-window p99 values and leaves it empty if any window has no
  completions. At 48 releases, p99 is effectively a maximum. p99.9 is
  omitted for fewer than 100,000 observations of that metric per window.
- Mixed windows offer a 256 KiB copy every 1 ms on a second thread,
  starting at the same epoch. CPU uses a host copy, GPU uses a separate
  PyTorch stream and pinned H2D with stream synchronization. This load
  includes host scheduling overhead. The per-window diagnostic target is
  zero foreground misses and at least 800 background completions/s out
  of 1,000 offered/s. Both workers stop on a fault.
- The full verifier checks the matrix, order, trace hashes, outcome totals,
  rates, quantiles and target decisions. For shorter pilot runs use
  `--releases 16 --rounds 1`. Restricting `--load`, `--burst` or `--period-us`
  produces a partial report that should fail the full verifier.
