# AXON Inference

AXON Inference runs a fixed graph on Linux from a C++23 application. The
optional Python tool converts a trusted `torch.export.ExportedProgram` to
AXIR v1. Running that artifact requires AXON, its linked native libraries
and, for CUDA builds, the CUDA driver and vendor libraries. The runtime
does no training, Python evaluation, operator lookup by name or JIT export.

## Run a synthetic model

Build the CPU SDK with CMake 3.20+, a C++23 toolchain and OpenSSL development
headers. The feature is opt-in. CPU builds need no CUDA toolkit.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=OFF -DAXON_WITH_INFERENCE=ON \
  -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/sdk" --component sdk
```

On a conversion machine with NumPy and PyTorch (tested with 2.10), run the
following in a scratch directory with the SDK path set appropriately.

```sh
export PYTHONPATH="$PWD/sdk/share/axon"
python3 - <<'PY'
import torch
from axon_export import export

torch.manual_seed(5)
net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.SiLU(),
                          torch.nn.Linear(32, 8)).eval()
x = torch.randn(4, 16)
export(torch.export.export(net, (x,)), "demo.axir")
x.numpy().astype("<f4").tofile("input.f32")
net(x).detach().numpy().astype("<f4").tofile("expected.f32")
PY
sdk/bin/axon_infer demo.axir input.f32 output.f32 50 1000 -1
python3 - <<'PY'
import numpy as np
np.testing.assert_allclose(np.fromfile("output.f32", "<f4"),
                           np.fromfile("expected.f32", "<f4"), rtol=1e-4, atol=1e-5)
PY
```

For an existing trusted archive, run `python3 -m axon_export model.pt2 model.axir`.
The module also ships in the CPU wheel. It imports torch only when converting.
The CLI accepts `MODEL INPUT OUTPUT [WARMUP REPEATS [DEVICE]] [options]`.
Raw files contain packed little-endian FP32 values. Omitted counts mean zero
warmups and one measured repetition after the first call. Each call includes
a double-precision sum of the complete output. JSON fields and benchmark
conditions are described in the [comparison guide](../benchmarks/inference/README.md).

## C++ API

Use `find_package(axon CONFIG REQUIRED COMPONENTS inference)`, link
`axon::inference` and set `CMAKE_PREFIX_PATH` to the SDK prefix.

```cpp
#include <axon/inference.hpp>
#include <vector>

int main() {
    auto engine = axon::inference::Engine::load("demo.axir");
    std::vector<float> x(engine.input().size(), 1.f), y(engine.output().size());
    engine.run(x, y);
    x.front() = 2.f;
    engine.run(x, y);
    return y.empty();
}
```

`Engine::from_bytes` also accepts an in-memory byte span. The engine takes a
snapshot. Release the artifact after construction. Supply disjoint, aligned,
exact-sized spans on every call and keep them alive until return. Each lane
rejects overlapping execution. A prepared background lane may run in parallel
with the foreground. Use disjoint caller buffers across concurrent calls.
On execution errors discard the output. Replace an engine after CUDA failure.
`diagnostics()` reports the checked payload digest, device, workspace, probes,
local comparisons and actual backend details. No background tuning occurs.

## What converts

One static packed 2-D FP32 argument and one matrix result. Weights can be
packed vectors or matrices. Vectors occupy one row. The converter checks the
graph signature, tensor metadata and current parameter and buffer storage.
All results are materialized in row-major layout, including transpose. The
interface preserves values, with no alias relationships or output views.

| IDs | Semantics |
| --- | --- |
| 1–4 | Sum, mean, maximum and minimum along the last axis with keepdim |
| 5 | Last-axis softmax |
| 8 | LayerNorm over the final dimension, positive FP32 epsilon and optional affine vectors |
| 11–13 | ReLU, exact GELU (erf), SiLU |
| 14, 18, 22 | Equal-shape add, row bias add, equal-shape multiply |
| 15–17 | Matrix transpose, matrix product, matrix product with transposed RHS. Linear lowers to 17 with optional 18 |
| 19 | Standalone single-head scaled dot-product attention with changing Q and constant equal-shaped K,V. Equal widths, scale 1/sqrt(width), no mask, causal mode, GQA or dropout |
| 20, 21, 23 | Tanh, sigmoid, softplus with beta 1 and threshold 20 |

The exporter accepts a subset of ATen overloads. See
[`axon_export.py`](../python/axon_export.py) for exact signatures.
Other operators and attributes, dynamic shapes, higher ranks, batched
products, arbitrary broadcasting, nonpacked inputs, mutation, training
graphs and multiple outputs fail closed. AXIR has no ONNX importer.
The benchmark can independently generate ONNX for ORT and TensorRT.
Use finite, representable activations. Reductions have different orders
across backends. The CPU row reductions use double accumulators for sums,
means and softmax denominators. Row normalization uses centered double moments. Do not
assume bitwise agreement with another FP32 runtime.

## Storage and execution

* CPU uses AXON `NumericPlan` products. Constant linear RHS matrices are
  packed once. Multi-node graphs consisting only of ordinary matrix products
  use a compact `task::GraphPlan`. Mixed graphs compute inclusive last uses
  and reuse the smallest sufficient free region. A result never clobbers an
  input read in that step. The final result goes into the caller's buffer.
* The default CPU path performs separate operations. `--fuse-cpu` requests
  single-use adjacent bias plus ReLU, SiLU or GELU and residual plus LayerNorm.
  On AVX2/FMA with M divisible by 4 and N divisible by 16, a product followed
  by bias can use a 4×16 kernel with an optional ReLU epilogue. Other shapes
  keep the native product. Inspect `tiled_linear` and `fused_pairs`.
* An explicit CUDA ordinal selects `ArrayContext`, resident constant
  snapshots, fixed device endpoints, pinned host staging and `OperatorChain`.
  Use `--replay` for CUDA Graph capture. Check diagnostics for actual replay,
  captures and rewrites. Required replay fails if capture fails. `--fuse-linear-bias` requests an eligible
  Lt bias epilogue. The activation remains separate on CUDA.
  `--fuse-add-norm` applies to an adjacent single-use add and non-affine
  LayerNorm. `--blas-lt` requests an isolated multi-column X @ W.
  `--duplex` uses two equal panels for an even-row standalone X @ W.
  These last two options are mutually exclusive and exclude replay.
* Attention uses `SplitAttention` with a complete host partition on CPU or a
  resident GPU tail. `--host-tokens=N` adds a CPU prefix on CUDA. The default
  is zero. The GPU returns partial summaries including the normalizer and
  maximum. No ordinary graph rewrites apply to this mode.
* The default CPU mixed-graph arena and CUDA device budget are each 1 GiB.
  The default pin budget is 256 MiB. Adjust `Options` before loading.
  `arena_bytes()` covers CPU intermediate and transpose scratch or the
  reserved compact GraphPlan payload. GraphPlan charges metadata to its
  budget too. For CUDA chains it covers the intermediates checked after
  construction, with device allocations separately bounded throughout.
  Attention reports its complete managed host payload including host K,V.
  These limits exclude the serialized model, CPU weight snapshots, packed
  copies, verification buffers, caller storage and opaque library allocations.
  Keep additional headroom for preparation and use external resource limits
  when accepting large files. The format limits storage, not execution time.

### Verification and adaptive profiles

Explicit CPU fusion and CUDA candidates must pass two deterministic
end-to-end probes against unfused CPU execution before use. Attention uses
the independent double-precision reference. A mismatch, overflow or
non-finite probe result raises an error. The componentwise threshold is
`1e-5 + 1e-4 * abs(reference)`. These are local smoke checks. Evaluate
representative inputs separately before adopting any execution mode.

`--fuse-cpu --tune` additionally runs 20 alternating pairs during preparation
with the existing AXON tuner and `Options::profile` (balanced by default).
The engine retains the baseline on an inconclusive comparison. This
in-process choice uses median and p95 of synchronous executions. It does
not estimate amortized setup, application throughput or tail latency at
other loads. The [offline profile tool](../benchmarks/inference/profile_cpu.py)
uses `axon_adaptive` for an exact-key, train/holdout CPU comparison including
setup and p99. The engine never scans for profiles or switches devices by
itself. A profile is local to its measured bindings and cannot authorize
different code, devices or workloads.

## Prepare a session

`<axon/inference_session.hpp>` adds `inference::Goal` and
`inference::Session::prepare(model, example, goal)`. You can also omit the
example and validate a declared shape. The installed runner accepts the
[synthetic model above](#run-a-synthetic-model).

```sh
profiles=$(mktemp -d)
sdk/bin/axon_infer_session demo.axir input.f32 measured.f32 \
  --mode latency --latency-us 1000 --profiles "$profiles"
sdk/bin/axon_infer_session demo.axir --shape 4x16 --mode strict \
  --deadline-us 100000 --concurrency 2 --async --trace result.jsonl
```

Preparation probes allowed resources, checks candidates against a CPU
reference, runs two paired measurement windows and verifies the selected
engine. Inspect `session.explain()` for candidate exclusions, settings,
the exact adaptive workload key and the final validation. Use `run(x,y)`
or the single-producer `try_submit(x)` and `try_take()` pair on queued
sessions. Keep successful results leased until consumption. Profiling,
printing diagnostics and destruction belong outside the deadline.

Specifying both a deadline and a period enables [fixed-arrival
qualification](../benchmarks/inference/arrivals.md). The planner replays
every scheduled request, checks the background delivery floor, validates
each candidate on freshly prepared engines and confirms the serving
instance. Catch `inference::NotQualified` and inspect `explain()` when no
route passes. For a delayed producer, use `try_submit_at(arrival, x)` to
keep the original absolute deadline.

CPU is the default. CUDA enumeration requires explicit permission, a
single full UUID and an idle-device check. A required SM split fails
closed. Strict mode bounds admission from observed latency under stated
conditions. It cannot guarantee forward progress or worst-case execution
time. See the [detailed design and limits](inference-session.ko.md),
[session benchmark](../benchmarks/inference/session.md) and
[optional Python adaptive approval](../python/axon_session_profile.py).

## Resource contracts and request deadlines

See the [execution contract](inference-latency.ko.md) and the
[latency matrix](../benchmarks/inference/latency.md). No configuration
guarantees a deadline. Read worker status, delivery certainty, observation
time and output lifetime separately.

* Bind `Options::expected_payload_sha256` to a known AXIR payload.
  Share a `ResourcePool` per device to charge the full `device_bytes` and
  `pinned_bytes` allowances before creating each engine. Engine destruction
  releases credits. A split engine claims the entire instance count in that
  pool. Instances outside the pool and vendor allocations remain independent.
* For standalone `X @ W`, set `lanes=true` for one CUDA ArrayPlan or
  `background=true` for a second lane using the same immutable weight.
  A positive `latency_sms` requires two verified nonempty Green Context
  partitions. It also selects the lane path. Set `chunk_bytes` and
  `chunks_per_wait` for bounded bulk DMA submissions. Set `latency_polls`
  and `bulk_polls` independently. The CPU control supports `background`
  with two independent numeric plans. The CLI exposes the solo controls
  as `--lanes`, `--latency-sms=N`, `--latency-polls=N`, `--device-bytes=N`,
  `--pinned-bytes=N`, `--arena-bytes=N` and `--payload-sha256=HEX`.
* The lane path rejects replay, CUDA rewrites, duplex and stream timing.
  Required chain replay uses a warm probe and requires capture and launch
  on the second probe. For a separate resident matrix product, `--blas-lt`
  requires an available algorithm. `--lt-slot=N` requests heuristic 1–8
  and `--lt-workspace-mib=N` caps it at 0, 1, 4, 16 or 32 MiB. Inspect the
  actual algorithm, workspace and tile in the plan. Profiles never grant
  permission to reduce a required partition or change an active service.
* `DeadlineService` in `<axon/inference_rt.hpp>` takes ownership of a prepared
  non-replay engine. Its single producer copies into preallocated storage
  and collects in order. One ordinary worker executes requests. A retained
  `ResultLease` prevents output reuse even after the next completion.
  Call `diagnostics()` only while both lanes are idle. Close, drain and
  destroy outside a deadline. The new `axon_infer_latency` tool measures
  through consumption and includes refused requests in deadline misses.

## AXIR v1 byte layout

All numbers are little-endian. There is no alignment padding.

| Section | Python struct format | Meaning |
| --- | --- | --- |
| 64-byte header | `<8sIIIIQ32s` | `AXONIR1\0`, version 1, precision 32, weight count W, node count N, total weight bytes, SHA-256 of everything following this header |
| 1 + W + N tensor records | `<III` | Positive rows, columns, stride equal to columns |
| N operator records | `<IIQQQdd` | Op ID, batches 1, references a/b/c, epsilon, scale 1. Epsilon defaults to 1e-5 and is adjustable only for LayerNorm |
| W weights | `<f` per element | Packed FP32 in declaration order |

Input ID 0 precedes weights 1..W, then results W+1..W+N. Omitted b/c use
UINT64_MAX. Every reference must precede its consumer. Only the last result
may be unused. N is 1..4096, W is 0..4096. Each matrix has at most 2^28
elements. Combined weights have at most 2^30 bytes. The loader checks the
exact file length, SHA-256, every output shape and operand contract,
bounds, strides and finite weights before constructing a plan. The digest
detects corruption. Authenticate the producer separately.

## CUDA and tests

Add `-DAXON_WITH_CUDA=ON -DAXON_WITH_CUDA_OPS=ON` and configure the
[CUDA toolkit paths](cuda-engine.ko.md). CUDA 12.x NVRTC builds the embedded
PTX for compute_70. Device execution still needs testing on the intended
hardware. Run `AXON_TEST_CUDA=1 ctest --test-dir build -R '^inference_cuda$'`
only on an isolated idle GPU with adequate memory. CPU CI includes the
native consumer, an installed SDK build, synthetic activity record validation
and, with `-DAXON_TEST_TORCH_EXPORT=ON`, the conversion and CLI round trip.
See the [benchmark guide](../benchmarks/inference/) for separate CUPTI,
stream timing and reference backend runs.

To check CUDA 12.x compilation separately on a machine without an idle GPU,
run `python3 -B tools/check_inference_cuda.py /path/to/libnvrtc.so.12`.
It requests SM70 and SM75 CUBINs from NVRTC and checks for the FP32 row
kernel in each image. The SDK build still embeds PTX. Neither offline
compilation nor a mocked stream test exercises the driver, cuBLAS, hardware
accuracy, throughput or device compatibility.
