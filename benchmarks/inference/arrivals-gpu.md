# Fixed arrivals on CPU, SM86 and SM120

[Recorded matrix](arrivals-matrix.json) · [Schedule and admission rules](arrivals.md) · [Separate closed-loop measurements](latency-cuda.csv)

The [measured runtime](https://github.com/MikaAriel/axon/commit/0c69741228a0a05a66231c1db743ac8097d0d3c9)
ran the same synthetic FP32 product on a Xeon w3-2423 CPU, RTX A4000
(SM86) and RTX PRO 4000 Blackwell (SM120). The CPU had the lowest p99
for this small 8 × 64 by 64 × 64 product in all four qualifying 1 ms cases.
All three devices met the tested 1 ms and 10 ms deadlines for bursts of
one and two. With three simultaneous requests, a two-slot queue was full
at 42 out of 128 arrivals, including the partial final group in the
denominator. All 12 such cases were unqualified.

## Fixed schedule

Each run used Linux x86-64, Release C++23, a mask of three otherwise idle
physical cores, normal scheduling at nice 10 and no real-time policy.
CPU and both GPUs ran sequentially. CUDA builds used 12.6 headers, cuBLAS
12.6.4.1 and driver API 13.5. GPU tests required a physical SM split and
verified the reported counts. The CPU reference also ran during GPU
preparation. Only the synthetic model, input and reference hashes appear
in the report. No application data or device identifiers are needed.

* Each foreground burst was scheduled every 2 ms. Mixed runs offered
  1,000 background requests/s with a floor of 500 consumed/s. Each window
  included 128 foreground offers. Latency starts at scheduled release and
  includes output consumption. The two queues had one and two slots.
* Every candidate had eight warmups per window, two tuning windows and
  two fresh checks. The selected routes also passed serving confirmation.
  The 24 selected routes had zero misses across 15,360 scheduled offers
  and delivered 11,520 of 11,520 background requests within the windows.
  These totals include tuning. The two independent checks alone covered
  6,144 scheduled foreground offers on selected routes.
* Across all 696 windows including rejected routes, there were 89,088
  foreground offers and 69,984 background offers. The 21,392 foreground
  misses were all full slots. Two background releases were skipped.
  Four background results crossed their own next release, but were
  consumed within the throughput window. A positive dispatch lag is
  counted separately from a missed deadline.
* The reported p99 values come from individual serving confirmations.
  There are too few deliveries per window for a useful p99.9 estimate.
  All 24 separate post-confirmation requests met their deadlines and
  matched the eager reference within 9.54 × 10⁻⁷ maximum absolute error.

| 1 ms deadline, final p99 in µs | CPU | SM86 | SM120 |
| --- | ---: | ---: | ---: |
| One, solo | 83.279 | 195.756 | 148.541 |
| One, mixed | 82.425 | 138.726 | 166.423 |
| Two, solo | 89.390 | 222.315 | 244.709 |
| Two, mixed | 90.186 | 209.522 | 200.499 |
| Two, mixed maximum | 90.654 | 213.604 | 228.351 |

In the last mixed 1 ms case, each GPU selected 256-byte background
chunks with one credit. The reported foreground and background SM
counts were 24 and 24 on SM86, 32 and 38 on SM120. Each selected CUDA
context recorded 8,413,184 peak device bytes and 16,384 peak pinned bytes
under AXON accounting. Driver allocations are additional. The 10 ms
mixed two-request cases selected four credits on both GPUs. Selection
can vary across runs.

In a separate mixed two-request trial at 1 ms, allowing CPU, unsplit
lanes and split lanes to compete selected CPU with two slots both times.
One unsplit SM120 candidate had zero misses during tuning, followed by 64
and 25 admission denials in the two independent checks. Its reservation
was 470,990 ns per outstanding request. Two reservations left 58,020 ns
for other costs including dispatch lag. The trial is outside the 36-case
matrix. To repeat it, omit `--require-split` from the native split command
while keeping `--cuda-idle` and the same device and limits.

## Separate CUDA checks

The physical `axon_inference_cuda_test` passed on both GPUs. This covers
changed inputs, replay, fusion, cuBLASLt, duplex, memory limits and
concurrent lanes. A separate single-call CUPTI observation after warmup
captured one kernel, one 2,048-byte copy each way and zero dropped
records per device. CUPTI 12.6 started on SM86 and failed to start on
SM120 with AXON activity status 5. Rebuilding the diagnostic adapter
against matching CUPTI 12.8.90 headers and library gave the following
results on the same runtime. These timings measure CUDA activity in
a separate chain invocation. They exclude most host costs and do not
measure physical PCIe bus traffic.

| CUPTI API 26 | Kernel µs | H2D µs | D2H µs |
| --- | ---: | ---: | ---: |
| SM86 | 3.072 | 0.544 | 1.312 |
| SM120 | 2.016 | 0.416 | 0.448 |

The [closed-loop CSV](latency-cuda.csv) uses the 24 plans from
[latency.py](latency.py) per GPU, including a CPU control. Each ran
in a fresh process with 50 warmups and 2,000 attempts. The native
`axon_infer_latency` command lines were generated by `Plan.cli`.
The harness checks for execution path, counts and both eager outputs
passed on all 48 rows. Peak process VRAM was sampled via NVML at a
requested 10 ms interval, including preparation. The largest samples
were 188 MiB on SM86 and 366 MiB on SM120. CPU controls have no VRAM
samples. RSS is the process high-water mark. Background throughput
equals `background_completed * 1e9 / elapsed_ns`.

| Unlimited mixed load | SM86 p99 / p99.9 µs | SM86 bulk/s | SM120 p99 / p99.9 µs | SM120 bulk/s |
| --- | ---: | ---: | ---: | ---: |
| Shared SMs | 52.02 / 59.45 | 26,596 | 70.45 / 79.87 | 24,093 |
| Eight foreground SMs | 50.40 / 56.04 | 25,671 | 52.27 / 57.73 | 34,043 |
| Split, 512 B, one credit | 65.43 / 73.29 | 7,421 | 52.97 / 58.93 | 7,190 |
| Split, 512 B, two credits | 66.90 / 79.30 | 11,913 | 61.67 / 75.89 | 8,952 |

Smaller DMA submissions reduced background throughput in these runs.
The four-slot admission case denied 1,949 of 2,000 offers on SM86 and
1,983 on SM120. Quantiles in those two rows describe only 51 and 17
deliveries. No default acceleration policy was changed. A single run
order and a bounded observation window cannot establish sustained
throughput, hard real-time guarantees, WCET or isolation of shared
resources. SM70, SM75, TensorRT and framework GPU comparisons remain
unmeasured in this experiment.

## Reproduce

Use the [CPU and CUDA builds](README.md). The conversion environment
used PyTorch 2.10 on CPU. Each run needs an unused output directory.
The run command uses the Python standard library to launch native CLI
processes and save local diagnostic files. On a separate test host,
copy the same fixture and installed binaries with their native libraries.
Allow one idle device at a time, verify reservations externally and supply
its full UUID. A failed device check stops the run. Keep raw files private.

```sh
b=benchmarks/inference
python3 -B "$b/run_arrival_matrix.py" fixture fixture
taskset -c "$CPUS" nice -n 10 python3 -IBS "$b/run_arrival_matrix.py" run fixture \
    --binary "$CPU_BIN/axon_infer_session" --out cpu
CUDA_VISIBLE_DEVICES="$SM86_UUID" taskset -c "$CPUS" nice -n 10 \
    python3 -IBS "$b/run_arrival_matrix.py" run fixture \
    --binary "$GPU_BIN/axon_infer_session" --split --out sm86
CUDA_VISIBLE_DEVICES="$SM120_UUID" taskset -c "$CPUS" nice -n 10 \
    python3 -IBS "$b/run_arrival_matrix.py" run fixture \
    --binary "$GPU_BIN/axon_infer_session" --split --out sm120
python3 -B "$b/collect_arrival_matrix.py" fixture cpu sm86 sm120 > report.json
python3 -B "$b/verify_arrival_matrix.py" report.json
```

The collector uses NumPy and targets this exact fixture and pair of GPU
models. For each route, the first two triples are tuning, then two checks
and any serving confirmation. Each triple gives foreground misses,
background results within the window and a pass flag. The `sms` tuple
contains requested, actual foreground, background and total SM counts.
The verifier checks the compact evidence without GPU access. It cannot
reconstruct every individual event or certify a new machine.

To run the closed-loop controls separately, follow the
[latency guide](latency.md), using `--device cuda --sample-vram`,
`--deadline-ns 1000000 --background-period-ns 1000000` and all other
defaults. The activity diagnostics use the [explicit CUPTI
build](README.md) and `axon_infer model.axir input0 new.f32 50 1000 0 --activity`.
