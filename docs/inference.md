# AXON Inference

AXON Inference runs a fixed graph on Linux from a C++23 application. The
optional Python tool converts a trusted `torch.export.ExportedProgram` to
AXIR v1. Running that artifact requires AXON, its linked native libraries
and, for CUDA builds, the CUDA driver and vendor libraries. The runtime
does no training, Python evaluation, operator lookup by name or JIT export.

For a trusted, prebuilt TensorRT 10 engine, see the separate
[TensorRT slot and benchmark](inference-tensorrt.ko.md). This opt-in module
has its own loader and does not change AXIR device selection.

## Run a synthetic model

Build the CPU SDK with CMake 3.20+, a C++23 toolchain and OpenSSL development
headers. The feature is opt-in. CPU builds need no CUDA toolkit.

```sh
cmake --preset inference -DBUILD_TESTING=ON
cmake --build --preset inference
ctest --test-dir build/inference --output-on-failure
cmake --install build/inference --prefix "$PWD/sdk" --component sdk
```

On a conversion machine with NumPy and PyTorch (tested with 2.10), run the
following in a scratch directory with the SDK path set appropriately.

```sh
export PYTHONPATH="$PWD/sdk/share/axon"
python3 - <<'PY'
import torch
from axon_export import export_model

torch.manual_seed(5)
net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.SiLU(),
                          torch.nn.Linear(32, 8)).eval()
x = torch.randn(4, 16)
export_model(net, x, "demo.axir")
x.numpy().astype("<f4").tofile("input.f32")
net(x).detach().numpy().astype("<f4").tofile("expected.f32")
PY
sdk/bin/axon_infer demo.axir input.f32 output.f32 --device cpu --warmup 50 --repeats 1000
python3 - <<'PY'
import numpy as np
np.testing.assert_allclose(np.fromfile("output.f32", "<f4"),
                           np.fromfile("expected.f32", "<f4"), rtol=1e-4, atol=1e-5)
PY
```

`export_model` traces code in a trusted CPU module. Call `eval()` on the
module first and supply one contiguous CPU FP32 matrix. Pass `packed=True`
to opt into the [packed tensor operators](#packed-tensor-graphs).
For an existing program use `export(program, path)` or `export_packed(program, path)`.
For an existing trusted archive, run `python3 -m axon_export model.pt2 model.axir`.
The module also ships in the CPU wheel. It imports torch only when converting.
Use `--help` for each runner's device and timing options. Options with values
accept both `--name value` and `--name=value`. The direct CLI still accepts
`MODEL INPUT OUTPUT [WARMUP REPEATS [DEVICE]] [options]`. Specify each setting
once. The direct runner can overwrite a separate existing output file. The
session runner requires a new one.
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
    std::vector<float> x(engine.input().size(), 1.f);
    auto y = engine.make_output();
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

## Python API

Build the CPU wheel with
`python -m pip install . -Ccmake.define.AXON_WITH_INFERENCE=ON`.
For a CMake build enable both `AXON_WITH_PYTHON` and `AXON_WITH_INFERENCE`.
With the `demo.axir` above, choose a fixed CPU engine for short jobs or let
`Session` measure alternatives for repeated calls.

```python
import json
import numpy as np
import axon

fixed = axon.load_cpu("demo.axir", fuse=False)
x = np.ones_like(fixed.input_buffer())
out = np.empty_like(fixed.output_buffer())
fixed.bind(input=x, output=out)
assert fixed.run() is out
saved = out.copy()

fused = axon.load_cpu("demo.axir", fuse=True)
print(json.loads(fused.explain())["parity_probes"])
fused.bind(x, out).run()

session = axon.prepare("demo.axir", example=x, cpu_threads=2, expected_calls=4096)
print(json.loads(session.explain())["selected"])
session.bind(x, out).run()
```

* `load_cpu(model, *, fuse=False)` loads a fixed CPU `Engine`. It skips the
  Session survey, profile access and CUDA. Its only option is a keyword-only
  boolean. `fuse=True` requests eligible CPU rewrites and runs two parity
  probes. Standalone attention requires `fuse=False` and always runs two
  reference probes. `explain()` returns engine diagnostics as JSON.
* `prepare` copies the optional representative input for its survey.
  Fill the run buffer separately. Use `profiles` for a private profile
  directory. Its JSON report includes the profile key and candidate selection.
  Neither synchronous Python entry point provides deadline admission.
* Both return an `axon.InferenceSession` with reusable, zero-filled input
  and output arrays. `bind` retains the supplied arrays and returns the
  session. Use plain, disjoint, aligned, C-contiguous 2-D NumPy arrays in the
  exact model shapes with native FP32 dtype and a writable output.
  `run(x)` overrides the input for one call. The next run overwrites the same
  output object. Copy any result you need to keep.
* Use the creating process and thread. Create a fresh session after a fork.
  Preparation and execution release the GIL. Keep the arrays unchanged and
  their storage valid throughout the call.

## What converts

The default `axon_export.export` accepts one static packed 2-D FP32
argument and one matrix result. For batched products and higher-rank
intermediates, see [packed tensor graphs](#packed-tensor-graphs). Weights can be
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

## Packed tensor graphs

`axon_export.export_packed(program, path)` accepts a trusted static
`torch.export.ExportedProgram` with one packed FP32 matrix input and one
matrix result. Tensor intermediates and constant weights can have one to
four dimensions. AXON keeps the final dimension as columns and folds
the other axes into rows in order. Two 3×4 matrices occupy one 6×4 matrix.
The native engine runs the resulting AXIR v1 file without Python.

### Convert a batch of products

This example multiplies each of two inputs by its own weight matrix and
sums the three rows of each product. It uses the [CPU SDK above](#run-a-synthetic-model).

```sh
export PYTHONPATH="$PWD/sdk/share/axon"
python3 - <<'PY'
import torch
from axon_export import export_packed

class Products(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.arange(24, dtype=torch.float32).reshape(2, 4, 3))

    def forward(self, x):
        return torch.bmm(x.reshape(2, 3, 4), self.w).sum(dim=1)

net = Products().eval()
x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
export_packed(torch.export.export(net, (x,)), "products.axir")
x.numpy().tofile("products.f32")
net(x).numpy().tofile("expected-products.f32")
PY
sdk/bin/axon_infer products.axir products.f32 result.f32 1 2 -1
python3 - <<'PY'
import numpy as np
np.testing.assert_allclose(np.fromfile("result.f32", "<f4").reshape(2, 3),
                           np.fromfile("expected-products.f32", "<f4").reshape(2, 3))
PY
```

For a trusted archive, run `python3 -m axon_export --packed model.pt2 products.axir`.
This selects a separate set of ATen overloads. Use the default converter
for standalone scaled dot-product attention, mean, maximum and minimum.

A penultimate-axis softmax immediately followed by a single consumer that
swaps the last two axes skips a pair of inverse transposes.

The [packed converter](../python/axon_tensor.py) supports these cases.

* Static views, reshape, unsqueeze and contiguous layout. Expansion repeats
  a leading singleton axis of a tensor of rank two or higher. Selection
  indexes the leading axis. Nontrivial slices use a nonempty final-axis
  interval with step one. Split accepts explicit positive sizes on the
  final axis and a static result index.
* Transpose of the last two axes and swapping the first two axes of a
  rank-three tensor. `torch.mm` takes rank-two operands and `torch.bmm`
  takes rank-three operands with matching batch counts. Linear and
  LayerNorm use the final axis.
* Add and multiply with equal shapes, a scalar or a supported row pattern.
  One operand must have the output shape. Among the leading axes of the
  other operand, every axis between the first and last varying axes must
  match the output. The final dimension is one or the output width.
  `torch.where` takes a constant Boolean vector with one entry per column
  and two equal-shaped FP32 tensors.
* A single-axis sum or softmax on either of the last two axes. Softmax
  over the penultimate axis transposes each batch before and after the
  row operation. Activations include ReLU, SiLU, exact GELU, sigmoid,
  tanh and default softplus.

Dynamic shapes, runtime masks, arbitrary permutations and broadcasts,
empty dimensions, mutations and unsupported operator variants are rejected.
Use packed CPU weights. The exporter checks shape, stride, dtype and finite
values. A reshape that preserves packed matrix dimensions can be omitted.
Emitted transforms materialize their outputs and count toward storage.

### Build the same graph directly

The [Graph API](../python/axon_packed.py) accepts packed NumPy FP32 weights
without importing PyTorch. Each value belongs to its graph and exposes a
`shape` pair. A weight is copied immediately. A vector becomes one row.

```python
import numpy as np
from axon_packed import Graph, Op

g = Graph((6, 4))
w = g.weight(np.arange(24, dtype=np.float32).reshape(8, 3))
y = g.emit(Op.BATCH_MATMUL, g.input, w, batches=2)
out = g.emit(Op.GROUP_SUM, y, batches=3)
assert out.shape == (2, 3)
g.save("direct.axir", out)
```

`g.emit(op, a, b=None, c=None, *, batches=1, epsilon=1e-5, scale=1.0)`
accepts an `Op` member or its integer ID and infers the result shape.
Weights may be declared between operations. `g.save(path, output=None)`
writes the final result and checks that the input, all constants and
all earlier results are consumed. An explicit output must be the final
result. Validation failures leave an existing artifact intact.

### Packed operator fields

In the [AXIR record](#axir-v1-byte-layout), `k` below is the positive
integer `batches` field. Group sizes must divide the row count exactly.
Set `scale` explicitly for slices, including `scale=0` to start at the
first row or column. Every other operation requires unit scale. Older
readers reject unfamiliar opcodes or unsupported batch counts.

| ID | Op | Packed semantics |
| --- | --- | --- |
| 16, 17 | BATCH_MATMUL, BATCH_MATMUL_T | Stack `k` products vertically. Each left matrix is M×K. Each right matrix is K×N for 16 or N×K for 17. Output is (k·M)×N. |
| 24 | RESHAPE | Preserve row-major element order and set the width to `k`, which must divide the element count. |
| 25, 32 | SLICE_COLS, SLICE_ROWS | Take `k` columns or rows from the nonnegative integer offset in `scale`. The interval must fit. |
| 26 | REPEAT_ROWS | Stack `k` copies of the entire matrix vertically. |
| 27 | BATCH_TRANSPOSE | Transpose each matrix independently, from (k·M)×N to (k·N)×M. |
| 28 | SWAP_GROUPS | Reorder the axes from (k, M, N) to (M, k, N) while keeping N columns. |
| 29, 30 | BROADCAST_MUL, BROADCAST_ADD | At `a[i,j]` multiply by or add `b[(i // k) % b.rows, j % b.cols]`. The row count of a is divisible by `k * b.rows`. The width of b is one or the width of a. |
| 31 | WHERE_COLS | For equal-shaped a and b, use a where `c[0,j] != 0` and b elsewhere. The FP32 mask has one row and the same width. Use `k=1`. |
| 33 | GROUP_SUM | Sum consecutive groups of `k` rows independently for each column. |

For the builder and converter tests, configure with
`-DAXON_TEST_TORCH_EXPORT=ON`, rebuild and run
`ctest --test-dir build -R '^inference_(packed|tensor)$' --output-on-failure`.
For the NumPy builder alone, run
`PYTHONPATH=python python3 -B tests/test_axon_packed.py build/inference/axon_infer`.
The tests compare synthetic outputs through the native CPU CLI and check
invalid shapes, slices, operands, weights and unsupported exports.

## Storage and execution

* CPU uses AXON `NumericPlan` products. Constant linear RHS matrices are
  packed once. Multi-node graphs consisting only of ordinary matrix products
  use a compact `task::GraphPlan`. Mixed graphs compute inclusive last uses
  and reuse the smallest sufficient free region. A result never clobbers an
  input read in that step. The final result goes into the caller's buffer.
* The default CPU path performs separate operations. `--fuse-cpu` requests
  single-use adjacent bias plus ReLU, SiLU or GELU and residual plus LayerNorm.
  Intermediate packed reshapes become views with extended producer lifetimes.
  On AVX2/FMA, an unbatched product followed by bias can use a 4×16 kernel
  with short row tails and an optional final 8 columns when N is divisible by 8.
  For one input row and K divisible by 8, linear with bias can read the
  original [N,K] weights directly. The horizontal reduction changes summation
  order. Both kernels can include ReLU. Inspect `tiled_linear`, `vector_linear`,
  `reshape_views` and `fused_pairs`.
* `axon_infer --cpu-tile-rows=N [--cpu-threads=T]` partitions row-independent
  graphs into disjoint blocks, sharing immutable weights. Keep the model,
  input and output before the flags. T counts the caller. Use
  `axon_infer_session model.axir --device cpu --cpu-threads 2` to compare
  eligible whole and blocked plans. CPU is the default. Explicit
  `--device auto --cuda-idle` allows CPU qualification if the idle probe fails.
  Required GPU isolation and external CUDA references cannot use this path.
  See the [CPU contracts and measurements](inference-cpu.ko.md).
* Small grouped products with dynamic transposed RHS can use a checked
  AVX2/FMA direct dot kernel. See [grouped CPU measurements](../benchmarks/inference/grouped.md)
  and `direct_grouped` in backend diagnostics.
* An explicit CUDA ordinal selects `ArrayContext`, resident constant
  snapshots, fixed device endpoints, pinned host staging and `OperatorChain`.
  Use `--replay` for CUDA Graph capture. Check diagnostics for actual replay,
  captures and rewrites. Required replay fails if capture fails. `--fuse-linear-bias` requests an eligible
  Lt bias epilogue. Combine it with `--fuse-mlp` to request an eligible FP32
  ReLU epilogue. The MLP flag also permits single-use bias/ReLU and 64-column
  residual/affine LayerNorm rewrites. `--single-wait` places pinned upload,
  computation and download on one foreground stream with one final wait.
  Capture covers compute only. Split transfers, Green Contexts and duplex
  exclude this option.
  `--fuse-add-norm` applies to an adjacent single-use add and non-affine
  LayerNorm. `--blas-lt` requests an isolated multi-column X @ W.
  `--duplex` uses two equal panels for an even-row standalone X @ W.
  These last two options are mutually exclusive and exclude replay.
* For a constant right operand in an unbatched X @ W or X @ W.T,
  `--fuse-cpu --cpu-panel 16` requests an AVX2/FMA tile up to 6×16.
  `--fuse-cpu --cpu-panel 32` and `--fuse-cpu --cpu-panel 64` use up to
  8×32 and 6×64 respectively. Both additionally require
  `AXON_WITH_AVX512=ON` and AVX-512F at runtime. The model input and original product each need at
  least two rows. The output width of the product must be divisible by the
  panel width. A one-row tile setting is invalid. Each weight and orientation
  shares one packed layout per engine. Check `cpu_panel` and
  `packed_panel_bytes` to see the selected width and extra arena cost.
* The default CPU mixed-graph arena and CUDA device budget are each 1 GiB.
  The default pin budget is 256 MiB. Adjust `Options` before loading.
  Use `--prepare-arena-bytes` (`Options::prepare_arena_limit` or
  `Goal::prepare_arena_bytes`) for a combined cap on concurrently live
  reference and candidate arenas. The serving lane must still fit
  `--arena-bytes`. With no combined cap, both use that limit separately.
  `arena_bytes()` covers CPU intermediate and transpose scratch or the
  reserved compact GraphPlan payload. GraphPlan charges metadata to its
  budget too. For CUDA chains it covers the intermediates checked after
  construction, with device allocations separately bounded throughout.
  Attention reports its complete managed host payload including host K,V.
  CPU panel storage counts toward the arena. These limits exclude the
  serialized model, CPU weight snapshots, other packed weight copies,
  verification buffers, caller storage and opaque library allocations.
  Keep additional headroom for preparation and use external resource limits
  when accepting large files. The format limits storage, not execution time.

### Standalone attention

The standard `SplitAttention` path runs on CPU or uses a resident GPU tail.
On CUDA, `--host-tokens=N` adds a CPU prefix (default zero). The GPU returns
partial summaries including the normalizer and maximum. For standalone
unmasked AXIR attention with constant K/V and no CPU prefix, append one of
these options to `axon_infer MODEL INPUT OUTPUT`.

| Options | Execution |
|---|---|
| `--attention blocked` | AVX2 CPU, four queries per block |
| `--attention vectorized` | AVX-512F/FMA CPU with `AXON_WITH_AVX512=ON`, 16 keys per vector and up to four queries at once |
| `--device cuda:0 --attention batched` | Resident GPU, full score matrix and operator workspace |
| `--device cuda:0 --attention fused` | Resident GPU, one 256-thread block per query |
| `--device cuda:0 --attention warp` | Resident GPU, one 32-thread warp per query, K packed during upload |

All except `batched` in this table require width 64 and 1–128 K/V tokens.
Invalid device, ISA, prefix or shape combinations fail at preparation.
The three GPU options support `--replay` after warmup. Capture covers compute
only. The engine uploads K/V once, then each call uploads Q and downloads the output.
Required capture failure rejects the plan. Attention excludes `--single-wait`,
`--profile-cuda`, CPU fusion and isolated lanes. Queue workers exclude replay.

For Q query rows, T K/V rows and P = 16 × ceil(T/16), the vectorized CPU
payload is `64*(P+T) + 64*Q + 4*P` FP32 elements for K/V, output and scores.
The vector exponential approximation and reduction order can affect rounding.
For fused and warp GPU execution the managed device and peak pinned payloads
are each `2*64*(Q+T)` FP32 elements. Steady pinned storage is `2*64*Q`.
These counts exclude driver and context overhead. See the
[kernel comparison](../benchmarks/inference/kernel-followup.ko.md).

### Verification and adaptive profiles

`Session` surveys eligible CPU panels from 32 input rows and short CPU
attention variants from four query rows. With an authorized idle GPU it
can compare eligible resident variants with and without replay. A plan
meeting the goal takes priority. For equally eligible latency candidates,
both measurement windows must show no increase in misses, p50, p99 or
amortized p50 and a lower p99 including amortized preparation cost.
Inspect `candidates`, `selected` and `validation` in the Session report.
`axon_infer_session --no-optimize` or `axon.prepare(..., optimize=False)`
keeps the original candidate set, including eligible CPU rewrites and tiles.
These measurements do not establish a worst-case deadline.

By default, CPU fusion and CUDA candidates must pass two deterministic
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

### Packed CUDA execution

For a contiguous FP32 OperatorChain, compare the following options under
the same bindings. Each option names a bit in `axon::cuda_options`.

| Runner option | SDK bit | Effect |
| --- | --- | --- |
| `--compact-pointwise` | `compact_pointwise` | One thread per element for bias, add, multiply, SiLU, sigmoid, softplus, ReLU and tanh |
| `--warp-rows` | `warp_rows` | One warp per row for sum, softmax and LayerNorm at widths 1 through 32. Wider rows use the original block kernel. |
| `--packed-views` | `packed_views` | Reuse the source of an internal packed reshape through its last reader, including branches. The final output is still materialized. |
| `--warp-rows --fp32-moments` | `warp_rows \| fp32_moments` | Explicit experimental LayerNorm candidate with centered, power-of-two scaled FP32 moments. An invalid computation retries the entire row in FP64. |

The default LayerNorm uses FP64 moments. The FP32 option changes rounding
and requires separate accuracy checks. Session keeps that option out of
automatic selection. It compares eligible packed kernels with and without
an Lt bias epilogue and considers CUDA Graph variants for direct execution.
Queued execution always uses the chained route. Check `operator_kernels`,
`reshape_views`, `captures` and `replay_calls` in the actual plan.
The device allocator charges live intermediates and the workspace required
by the prepared products. A chain of zero-workspace Lt products needs no
ordinary GEMM workspace. A remaining ordinary product keeps that reservation.

An isolated `--activity` run records one extra call after latency sampling.
Each entry in `activity.kernel_intervals_ns` contains the start relative
to the first GPU activity and the duration, ordered by start. Library
calls can issue multiple kernels. These intervals alone cannot identify
the source operator or tell whether reads hit L2.

### CUDA-only reference checks

The normal loader uses its own CPU oracle. An application with a trusted
CUDA oracle can instead call `Engine::load_cuda_checked(path, options, refs)`
or `Engine::from_bytes_cuda_checked(bytes, options, refs)`. Specify
`options.device` and `options.expected_payload_sha256`. For Session use
`Session::prepare_cuda_checked(path, goal, payload_digest, refs)` with
`goal.cuda_idle=true`. These entry points require the exact AXIR payload
digest, two finite packed FP32 output matrices in order, a CUDA operator
chain and no background workload. They exclude CPU execution and CPU
fallback. Supply the digest from a trusted manifest. The payload checksum
alone does not authenticate a model or reference file.

For each probe number `p` in `0, 1`, the element at zero-based flattened
input index `i` is `(((37*i + 13*p) % 101) - 50) / 64`. Evaluate those
two inputs on the independent model in inference mode. Concatenate the
outputs in row-major order without a header. Session measures the probes,
binds the hash of both outputs into the adaptive key, and reports
`external_cuda_probes` and `reference_sha256`. An input file passed to the
Session CLI supplies the first user request after qualification.
Validate additional inputs separately. Two probes cannot establish
equivalence over an input distribution.

See the [synthetic packed experiment](../benchmarks/inference/packed.md)
for setup, CLI examples, checks and reproducible comparison steps.

## Prepare a session

`<axon/inference_session.hpp>` adds `inference::Goal` and
`inference::Session::prepare(model, example, goal)`. You can also omit the
example and validate a declared shape. The installed runner accepts the
[synthetic model above](#run-a-synthetic-model).

With `using namespace std::chrono_literals;` in scope, use
`Goal::for_latency(1ms)` for a target, or
`Goal::strict_periodic({.period=10ms, .deadline=5ms, .concurrency=2})`
for periodic admission with qualification. The existing nanosecond fields
remain available. Allocate `auto y = session.make_output();` before the
loop and reuse it with `session.run(x, y);`. The caller owns the buffer.
Linking `axon::inference` also exposes the session API through `<axon/axon.hpp>`.

Set `goal.expected_calls` to the number of calls per prepared engine.
`goal.samples` controls measurement window size. Both default to 128.
Latency ranking amortizes setup over the former. Target checks use actual
latencies. An eligible CPU tile can compete even when an idle GPU is present.
For a direct measurement including search overhead and all consumed results,
use [axon_session_total](../benchmarks/inference/total.md).

```sh
profiles=$(mktemp -d)
sdk/bin/axon_infer_session demo.axir input.f32 measured.f32 \
  --mode latency --latency-us 1000 --expected-calls 1024 --profiles "$profiles"
sdk/bin/axon_infer_session demo.axir --shape 4x16 --mode strict \
  --deadline-us 100000 --concurrency 2 --async --trace result.jsonl
```

Preparation probes allowed resources, checks candidates against the selected
reference, runs two paired measurement windows and verifies the selected
engine. Inspect `session.explain()` for candidate exclusions, settings,
the exact adaptive workload key and the final validation. Use `run(x,y)`
or the single-producer `try_submit(x)` and `try_take()` pair on queued
sessions. Keep successful results leased until consumption. Profiling,
printing diagnostics and destruction belong outside the deadline.

`prepare_family(model, canaries, goal)` accepts two distinct, finite FP32
inputs packed consecutively (`--canaries FILE`). This explicitly binds the
profile to both ordered examples independently of the subsequent request.
The default key still binds the exact example. If both recheck windows
exceed the saved p50 or p99 by over 25%, the planner expands the shortlist
and reports `cache_drift`. Scheduled validation always checks all candidates.

Specifying both a deadline and a period enables [fixed-arrival
qualification](../benchmarks/inference/arrivals.md). The planner replays
every scheduled request, checks the background delivery floor, validates
each candidate on freshly prepared engines and confirms the serving
instance. Catch `inference::NotQualified` and inspect `explain()` when no
route passes. For a delayed producer, use `try_submit_at(arrival, x)` to
keep the original absolute deadline.
`try_consume(callback)` measures until a synchronous `noexcept` callback
returns a validity flag. It skips failed and uncertain outputs. Confirm the
ticket, success, certainty, worker `late` and `delivery_late` before taking
action. Strict scheduled reservation sums measured stage maxima after
removing only demonstrated overlap with older requests. Producer lag
already reduces the time remaining at admission.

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
| N operator records | `<IIQQQdd` | Op ID, batches, references a/b/c, epsilon, scale. Batches and scale default to 1 with [packed exceptions](#packed-operator-fields). Epsilon defaults to 1e-5 and is adjustable only for LayerNorm |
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
