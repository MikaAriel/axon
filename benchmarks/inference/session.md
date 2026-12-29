# Session preparation and delivery on CPU

[Implementation](https://github.com/MikaAriel/axon/commit/f720b422ce4b22200896a15391a9de7ae36d0a08) · [Runner](session.py) · [Recorded measurements](session-cpu.json) · [Session API](../../docs/inference-session.ko.md)

## Reproduce

Follow the [portable CPU instructions](README.md#reproduce-on-cpu).
Use three available logical CPUs on separate cores within your allowed mask.
Set `CPUS` to their comma-separated IDs. The runner disables CUDA.

```sh
taskset -c "$CPUS" nice -n 10 python3 -B benchmarks/inference/session.py \
  --binary build/sdk-test/prefix/bin/axon_infer_session > measured.json
```

The recorded run used a shared x86-64 Linux host, GCC 13.3 Release, a
three-CPU affinity mask and normal scheduling at nice 10. Threads could
migrate inside the mask. The math library was the same as in the
[original CPU series](cpu/). The input was a seeded 8 × 64 FP32 tensor
with fixed 64 × 64 weights. The [fixture](compare.py) used PyTorch 2.10
on CPU for export and eager reference results. Model and binary hashes
are in the JSON. Each row ran in a new process with the cache disabled.
This is one pass in the order shown. The host was shared and had no
dedicated CPU reservations.

## Measured results

Preparation includes capability detection, candidate ranking and final
validation. Warm times in µs are the selected engine's **final validation**
window after 32 warmups. Each window comprised 2,000 requests. Latency runs
from release through a sum of all FP32 output elements in FP64. In the
queued case this includes input copying and result collection. Per-element
checking follows the sum and is included in the window's elapsed time.
The records/s field in JSON includes those checks and instrumentation.

| Mode | Load | Route | Prepare ms | p50 µs | p95 µs | p99 µs | p99.9 µs | Max µs | Background/s | Peak RSS KiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| latency | solo | cpu | 44.997 | 2.318 | 3.313 | 4.058 | 17.590 | 21.544 | 0 | 10964 |
| throughput | solo | cpu | 45.744 | 2.327 | 2.346 | 3.448 | 12.022 | 17.553 | 0 | 10908 |
| strict | solo | cpu-q2 | 151.197 | 12.122 | 17.217 | 23.669 | 35.853 | 86.839 | 0 | 11272 |
| latency | mixed | cpu | 48.697 | 2.424 | 2.473 | 2.743 | 11.355 | 15.439 | 311132.2 | 11096 |
| throughput | mixed | cpu | 48.369 | 2.420 | 2.498 | 3.841 | 14.029 | 36.486 | 316239.2 | 11092 |
| strict | mixed | cpu-q2 | 167.079 | 18.046 | 20.755 | 31.196 | 39.316 | 50.225 | 319733.1 | 11316 |

Mixed rows used one concurrent checked background caller on the same
model during preparation and validation. The CLI also made a single
post-preparation request after that caller stopped. Its separate
`request_ns` includes full result consumption. Each of the six output
arrays matched the eager reference with maximum absolute error below
7.16 × 10⁻⁷. The JSON peak is the CLI's Linux VmHWM through that request.

Strict used asynchronous submission, up to two outstanding requests,
no release period and a deliberately loose **100 ms** deadline. Each
strict validation window had 0/2,000 misses. The resulting admission
estimates were 86.839 µs solo and 51.395 µs mixed, using the maximum
over all three windows for each selected route. The other modes had no
deadline. This graph has a single direct CPU candidate, so the direct
rows show run variation. Neither the observed maximum nor zero misses
establishes WCET, hard real-time delivery or a guarantee under another
load. See the [independent load matrix](latency-results/) for shorter
deadlines, refusals and reversed order. GPU kernels, PCIe and VRAM
remain unmeasured here.
