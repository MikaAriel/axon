# Packed FP32 comparison

Use an [installed inference SDK](../../docs/inference.md) and NumPy.
The fixture uses synthetic values only. A dense product, bias and SiLU
feed a packed reshape, short LayerNorm and group sum. The reference computes
in double precision and rounds the outputs to FP32. It generates the two
independent verification matrices and one held-out input.

```sh
export PYTHONPATH="$PWD/sdk/share/axon"
work=$(mktemp -d)
digest=$(python3 -B benchmarks/inference/packed.py "$work/data")
d="$work/data"
sdk/bin/axon_infer "$d/demo.axir" "$d/input.f32" "$d/cpu" 1 3 -1
python3 -B benchmarks/inference/packed.py "$d" --check "$d/cpu"
```

Use an authorized, idle, display-free GPU, with its full UUID as the sole
entry in `CUDA_VISIBLE_DEVICES`. Confirm reservations separately. Device
zero below refers to the visible ordinal. Keep background load, clocks,
affinity, device and payload identical across variants.

```sh
run_packed() {
  label=$1
  shift
  sdk/bin/axon_infer "$d/demo.axir" "$d/input.f32" "$d/$label" 20 1000 0 \
    --payload-sha256="$digest" --cuda-probes="$d/probes.f32" "$@" > "$d/$label.json"
  python3 -B benchmarks/inference/packed.py "$d" --check "$d/$label"
}
run_packed baseline --replay
run_packed pointwise --replay --compact-pointwise
run_packed warp --replay --compact-pointwise --warp-rows
run_packed views --replay --compact-pointwise --warp-rows --packed-views
run_packed moments --replay --compact-pointwise --warp-rows --packed-views --fp32-moments
run_packed bias --replay --compact-pointwise --warp-rows --packed-views --fp32-moments --fuse-linear-bias
```

Collect prepare and first-call times separately. Compare warm p50, p95,
p99, p99.9 and maximum through the full output checksum. Record RSS,
pinned bytes and device reservations. These reservations exclude opaque
driver and library memory. Repeat in reverse order and vary the input,
including extreme values, before choosing a route. Inspect actual kernel
names, captures and fused counts. A request for a rewrite can have zero
eligible nodes. On an isolated diagnostic run with compatible CUPTI,
append `--activity` to obtain kernel intervals and host copy bytes and
durations. Check the [comparison harness](README.md) for backend accounting.

For a separate fixed-arrival test, use the Session CLI. Its calibration
uses the probe pair. The held-out request follows successful qualification.
The example has one slot and one scheduled request per period. Try a
second run with `--burst 2` and a fresh output path to expose overload.

```sh
sdk/bin/axon_infer_session "$d/demo.axir" "$d/input.f32" "$d/session" \
  --cuda-idle --payload-sha256 "$digest" --cuda-probes "$d/probes.f32" \
  --mode strict --deadline-us 10000 --period-us 10000 --concurrency 1 \
  --async --samples 128 --repeats 2 --profiles "$work" > "$d/qualification.json"
python3 -B benchmarks/inference/packed.py "$d" --check "$d/session"
```

Exit code 2 and `qualified=false` indicate that no candidate qualified.
Inspect all planned arrivals, including rejected requests. The queued
path disallows graph replay. The FP32 moments candidate is explicit-only.
These measurements cannot establish a worst-case execution time or a hard
deadline guarantee. For a separate supported mixed workload see the
[fixed-arrival matrix](arrivals.md).
