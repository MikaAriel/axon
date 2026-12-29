# Grouped CPU inference

The [fixture](cpu_grouped.py) slices one FP32 input into Q, K and V. Each group computes
`softmax(Q @ K.T) @ V` without scaling or masking. K is derived from the request.
The runner repeats the same input for each timed call and uses an independent NumPy
reference. A single CPU thread consumes every output with an FP64 sum. The tensor
written at the end of each process is checked element by element outside the timer.

## Reproduce

Build the [CPU inference tools](../../docs/inference.md#run-a-synthetic-model). Use
a permitted logical CPU on an AVX2/FMA host for the direct kernel.

```sh
export PYTHONPATH=python
taskset -c "$CPU" nice -n 12 python3 -B benchmarks/inference/cpu_grouped.py build \
  --groups 6 --tokens 5 --width 64 --require-direct --warmup 50 --repeats 1000 --rounds 2
python3 -B benchmarks/inference/verify_grouped.py
```

The CSV lists all 12 argument triples. Omit `--require-direct` for the 33-column control
or on CPUs without the required ISA. The verifier regenerates the fixtures and checks
identities, row ordering, checksum bounds, percentile order and storage accounting.
It does not rerun the historical timing experiment.

## Results

[All 48 rows](grouped-cpu.csv) include preparation, first call, warm p50 through
p99.9, maximum, Linux process VmHWM, arena size, hashes and output checks. The
measurements used GCC 13.3, Release portable x86-64 with runtime AVX2/FMA dispatch,
one allowed logical CPU on a shared host. Each variant started a new process
in each round. Round two reversed the order. Values below are µs per request,
round one / round two. G denotes groups, T tokens per group and D the width.

| G × T × D | Default p50 | Direct p50 | Default p99 | Direct p99 | Saved bytes |
| --- | --- | --- | --- | --- | --- |
| 6 × 5 × 32 | 14.36 / 14.35 | 8.04 / 8.03 | 22.84 / 23.42 | 14.79 / 13.55 | 640 |
| 6 × 5 × 64 | 25.04 / 25.06 | 13.64 / 13.66 | 35.79 / 39.55 | 22.42 / 27.64 | 1280 |
| 6 × 29 × 32 | 115.68 / 115.78 | 111.75 / 111.83 | 137.07 / 144.14 | 131.18 / 134.55 | 3712 |
| 2 × 64 × 64 | 199.27 / 199.34 | 240.04 / 241.66 | 240.67 / 298.70 | 279.87 / 290.12 | 16384 |

The maximum absolute difference across saved outputs was 1.50e-7 or less.
The direct kernel removes a single T × D FP32 transpose panel, shared across
groups in the control. Total RSS also includes code, weights, allocator state,
and preparation. Reducing scratch did not always improve latency.

A separate Session run with 50 warmups and 1,000 samples chose the fused candidate
for 6 × 5 × 64 and the control for 6 × 29 × 32 and 2 × 64 × 64. The session uses
two inputs, setup amortization and a final validation. These measurements are
closed loop. For a deadline use [fixed arrivals](arrivals.md) and qualify the
actual model and offered load independently.
