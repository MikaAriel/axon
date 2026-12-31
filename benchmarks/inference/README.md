# FP32 inference benchmarks

The [bare-metal study](metal.ko.md) covers fresh processes, warm calls, a Python
bridge, [identical TensorRT plans](trt_pair.md), [training input](train-input.md)
and [periodic arrivals](offer_pair.md). Use Python 3.11+ with NumPy 2 from the
repository root to check the [published tables](metal-results/) and generate
an offline viewer without a GPU, a model download or PyTorch.

```sh
python3 -B benchmarks/inference/metal_report.py --html comparison.html
```

## Synthetic FP32 inference benchmark

See the [packed tensor experiment](packed.md) for an independent synthetic oracle, CUDA kernel options and fixed arrivals.
Run from the repository root on Linux. The target is one request from a packed
FP32 host input to a fully consumed host result. The native subprocess runs
`axon_infer`. Only fixture generation, conversion and the reference backends
use Python.

[Recorded CPU results](cpu/) include both latency and setup, plus a separate
offline CUDA compiler check. Run `python3 -B benchmarks/inference/verify.py`
to check report consistency and regenerate the table.

For the separate [deadline and load matrix](latency.md), use
`axon_infer_latency`. It includes concurrent work, p99.9, maximum, refused
requests, deadlines and [recorded CPU observations](latency-results/).

For the [Session planner measurements](session.md), use `session.py`.
This checks the actual installed runner, all three modes and a competing
caller during calibration.

For [paired fresh-process totals](total.md), run `python3 -m axon_session_total`.
It times preparation through consumption of result N and checks the proposed
policy in a separate set of alternating trials. The [device search](total.md#device-search-on-2026-12-29)
compares fused CPU execution to an automatic CPU and CUDA survey on two physical GPUs.

Use [fixed-arrival replay](arrivals.md) to check a deadline and period,
including bursts, rejected offers and a background throughput requirement.

[CPU, SM86 and SM120 results](arrivals-gpu.md) cover 36 fixed schedules,
separate CUDA activity timing and 48 closed-loop controls.

[Grouped CPU products](grouped.md) use a synthetic changing RHS and include
12 shapes with both latency wins and regressions. The optional
[TensorRT runner](../../docs/inference-tensorrt.ko.md) compares two transfer
schedules on one trusted engine and reports resident timing separately.
[SM86 and SM120 measurements](tensorrt-synthetic.csv) include two fresh
processes per device on a synthetic 6 × 32 FP32 MLP. See the
[measurement boundaries](../../docs/inference-tensorrt.ko.md#합성-모델-실측)
before comparing the three routes.

## CPU row blocks

After building the tools, run the [NumPy fixture](cpu_tiles.py) on an allowed
two-CPU set. Use `--threads 1` for single-worker environments.

```sh
PYTHONPATH=python python3 -B benchmarks/inference/cpu_tiles.py build \
  --threads 2 --warmup 50 --repeats 1000 --rounds 2
```

The experiment consumes every output and checks the saved tensor against a
separate reference. [Measurements and limitations](../../docs/inference-cpu.ko.md)
include the short Session smoke and the unpartitioned controls.

## Reproduce on CPU

Use a C++23 compiler, CMake, OpenSSL development files and a Python environment
with matching development headers for Inductor. The reference harness has
been exercised with Python 3.12, NumPy 2.5.1, torch 2.10, ONNX 1.20.1 and ONNX
Runtime 1.24.4. ONNX and ONNX Runtime are optional.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_INFERENCE=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=OFF -DAXON_WITH_CUDA=OFF \
  -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF
cmake --build build --target axon_infer --parallel 2

# Choose one available CPU from the process affinity mask.
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" python3 benchmarks/inference/compare.py \
  --binary build/axon_infer --rows 8 --width 64 --warmup 50 --repeats 1000 > result.json

# Check a candidate separately. Inspect diagnostics.candidate_selected and fused_pairs.
taskset -c "$cpu" python3 benchmarks/inference/compare.py --backends axon \
  --axon-option=--fuse-cpu --axon-option=--tune > tuned.json
```

The harness limits OpenMP, OpenBLAS, MKL, torch and ORT to one thread and
uses a fresh Inductor cache per worker. It hides CUDA devices for CPU runs.
Record the machine, compiler, CMake flags, affinity and competing load
alongside the JSON. Each process measures one backend in sequence. Repeat
with a different `--backends` order to check sensitivity to drift.

### Fixtures and checks

| `--workload` | Static graph for input `[rows, width]` |
| --- | --- |
| `mlp` (default) | Linear to twice the width, ReLU, linear back to width, residual add, affine LayerNorm |
| `mlp-no-affine` | Same structure with no affine normalization parameters |
| `gemm` | One matrix multiply with a constant square weight |
| `attention` | Single-head scaled dot-product attention with constant square K and V, no mask or dropout |

All backends use the same seeded synthetic weights and two inputs. Compare
the input and weight hashes across runs. The first input is repeated for
latency. Both full host outputs must match the eager CPU reference within
`atol=2e-5`, `rtol=1e-4`. Python backends check the second input with the
same prepared object. AXON uses a second CLI invocation for that check.
The harness checks the reported AXON device and payload hash. Missing optional
packages and CPU-only TensorRT exclusions appear as skips. A failed build,
execution or validation gives an error row and a nonzero exit. A run with
only skipped backends also exits nonzero.

### Reading the JSON

- `build_ns` covers separate artifact generation, including model reconstruction.
  AXON uses `torch.export` and the AXIR writer. AOTInductor uses
  `aoti_compile_and_package` and loads the resulting package in another process.
  ORT and TensorRT use a checked opset 17 ONNX export. TensorRT reports
  `engine_build_ns` separately.
- `prepare_ns` covers backend setup, including model loading, native buffer
  preparation and any requested AXON checks or tuning. `first_ns` measures
  the first consumed request, including lazy compilation for `torch.compile`
  with full-graph, static Inductor. `cold_ns` sums those two measurements.
  Process startup, initial library imports, fixture generation, input/output
  file I/O and the separate artifact build are excluded. OS caches stay intact.
- `p50_ns`, `p95_ns` and `p99_ns` are nearest-rank wall times after the first
  call and warmups. Each sample includes the backend API call, any host/device
  copies and completion waits, and a float64 sum of every output value. Native
  code uses C++ accumulation and Python uses NumPy. These are application-level
  timings, including each interface's overhead.
- `rss_kib` uses Linux `/proc/self/status` VmHWM in the execution process.
  It includes runtime libraries and in-process preparation. Separate build
  tools and their memory are excluded. `arena_bytes` is AXON workspace only.

## Optional CUDA diagnostics

Use a compatible CUDA build with `AXON_WITH_CUDA=ON` and
`AXON_WITH_CUDA_OPS=ON`. Select one **idle, reserved-for-testing** device
explicitly via `CUDA_VISIBLE_DEVICES` before passing `--device cuda`. The
harness checks visibility syntax only. Confirm device availability and
memory headroom independently. TF32 is disabled. ORT requires its CUDA
provider with CPU fallback disabled. The TensorRT adapter targets 10.x
and rejects versions above 10.4 on SM70. Backend support depends on the
actual hardware, driver and installed libraries.

```sh
python3 benchmarks/inference/compare.py --binary build-cuda/axon_infer \
  --device cuda --workload mlp > cuda.json
python3 benchmarks/inference/compare.py --binary build-cuda/axon_infer \
  --device cuda --workload mlp-no-affine --backends axon \
  --axon-option=--replay --axon-option=--fuse-linear-bias --axon-option=--fuse-add-norm
python3 benchmarks/inference/compare.py --binary build-cuda/axon_infer \
  --device cuda --workload gemm --backends axon --axon-option=--duplex
python3 benchmarks/inference/compare.py --binary build-cuda/axon_infer \
  --device cuda --workload attention --host-tokens 16 --backends axon
```

Request `--axon-option=--blas-lt` separately for GEMM. Duplex requires an
even row count. Inspect the plan diagnostics for actual rewrites and replay.
For a separate diagnostic run, `--axon-option=--profile-cuda` adds stream
event intervals for resident plans, including possible host submission gaps.
`--axon-option=--activity` requests a separate CUPTI capture in a build with
`AXON_WITH_HETEROGENEOUS=ON`, `AXON_WITH_ADAPTIVE=ON` and
`AXON_ADAPTIVE_WITH_CUPTI=ON`. Use an isolated process without another
profiler and check capture completeness. CUDA transfer payload bytes and
AXON allocation counters describe the instrumented execution. Whole-device
VRAM peaks and physical PCIe bus traffic require separate device telemetry.
Keep instrumented runs separate from latency comparisons. A CPU result or
successful CUDA build leaves GPU performance unmeasured.

## Check a local adaptive CPU profile

```sh
taskset -c "$cpu" python3 -B benchmarks/inference/profile_cpu.py \
  --binary build/axon_infer --calls 1000
```

This optional Python 3.11+ check runs four fresh CLI processes on the default
MLP. It reverses baseline and `--fuse-cpu` order for a second, held-out input.
Both outputs on each input must match the full eager reference. It verifies
the payload, CPU placement and two fused pairs before asking `axon_adaptive`
to compare at least 100 samples per arm. Setup includes the first call.
`process_ns` lists [baseline, fused] wall totals including launch and file I/O,
first for selection and then for holdout. Both policy decisions and both
totals must favor fusion to publish. A fresh lookup checks the receipt against
the same binary, linked libraries, graph, boot, affinity and call count.

Profiles use a temporary directory by default. To keep an accepted profile
for inspection, pass `--private-dir` with an existing canonical, owner-only
directory. `published=0` keeps the baseline for this check. The script never
deploys a profile or changes the default CLI route.

## Optional process VRAM sampling

For a separate instrumented CUDA run, install `nvidia-ml-py` and set
`CUDA_VISIBLE_DEVICES` to one full `GPU-…` UUID for the reserved idle GPU.
Pass `--device cuda --sample-vram` to `compare.py`. Each backend's
`process_vram` reports its execution subprocess's observed peak bytes,
sample count and requested 10 ms polling interval. Sampling spans setup,
first call, warmups, repeated calls and process teardown. Artifact builders,
other PIDs and the second AXON validation process are excluded. Short spikes
can be missed. Missing or unsupported process accounting fails the run.
Keep latency results from the uninstrumented run. Exercise the sampler
without hardware using `python3 -B benchmarks/inference/test_vram.py`.
