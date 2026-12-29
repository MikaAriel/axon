# Recorded inference measurements

The [harness](../compare.py) measured the installed Release CPU SDK from
[`86f518a`](https://github.com/MikaAriel/axon/commit/86f518a222da2e965397c1c608e061aff7177e1a).
The compiler was GCC 13.3 on x86-64 Linux with AVX2 and FMA, using the
[portable CPU configuration](../README.md#reproduce-on-cpu). The CLI and
math library came from the relocated `sdk_installed` test prefix. The
SHA-256 of `libaxon_math.so` was
`ac1f86000cfe9098ae5f67fc7834497602458b6e3a78d60b91c4ba915f680473`.
The JSON files include the executable, harness, artifact and synthetic input
digests. There are no model files in this directory.

Each run used one pinned logical CPU, nice level 10, one thread, FP32
inputs of shape 8 × 64, 50 warmups and 1,000 timed requests. The machine
was shared, with other work on other CPUs. Cold preparation and first call
are each a single observation. Times include consumption of all output
values. Differences include the native and Python interfaces, runtime
initialization and the cost of the consumer. They do not isolate kernel
speed. Only one backend order was timed per graph in this series.

```sh
# After building all targets from the repository root
ctest --test-dir build -R '^sdk_installed$' --output-on-failure
binary=build/sdk-test/prefix/bin/axon_infer
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
for name in mlp fused attention gemm; do
    if [ "$name" = fused ]; then
        set -- --backends axon --axon-option=--fuse-cpu
    else
        set -- --workload "$name"
    fi
    taskset -c "$cpu" nice -n 10 python3 -B benchmarks/inference/compare.py \
        --binary "$binary" "$@" > "$name.json"
done
```

The fused MLP run requested the checked CPU candidate explicitly. Both
linear products used 4×16 tiles. The first included ReLU and the second
fed an add and affine LayerNorm. Its intermediate arena was 6,144 bytes
versus 8,192 bytes for the baseline. Preparation includes two verification
calls on that path. The timing table excludes offline building of model
artifacts. See `build_ns` for export and packaging times. The
[report checker](../verify.py) only checks stored fields. Rerun the
harness to validate the numerical results on another machine.

The separate [CUDA 12.6 check](cuda-compile.json) used
[`tools/check_inference_cuda.py`](../../../tools/check_inference_cuda.py)
to compile the row operators for SM70 and SM75 without opening a device.
GPU execution, TensorRT, physical PCIe traffic, kernel timings and GPU
memory remain unmeasured in this series.

## Latency and memory

| Graph | Backend | Prepare ms | First ms | p50 µs | p95 µs | p99 µs | Peak KiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp | axon | 4.714 | 0.027 | 17.409 | 18.404 | 26.890 | 8664 |
| mlp | eager | 6.832 | 1.122 | 142.130 | 172.554 | 196.786 | 473688 |
| mlp | compile | 2206.880 | 15696.802 | 222.274 | 257.753 | 278.280 | 694356 |
| mlp | aoti | 7550.667 | 1.136 | 114.985 | 139.336 | 151.496 | 593764 |
| mlp | ort | 10.408 | 0.960 | 42.509 | 56.066 | 62.521 | 57840 |
| fused | axon | 5.737 | 0.013 | 11.051 | 11.116 | 18.904 | 8748 |
| gemm | axon | 4.320 | 0.032 | 3.584 | 4.587 | 5.463 | 8588 |
| gemm | eager | 4.779 | 0.575 | 35.110 | 53.672 | 109.471 | 472468 |
| gemm | compile | 1929.336 | 4003.750 | 143.082 | 188.852 | 242.228 | 681756 |
| gemm | aoti | 8373.584 | 1.781 | 79.207 | 102.072 | 114.276 | 592828 |
| gemm | ort | 10.133 | 0.832 | 25.663 | 35.513 | 44.118 | 57184 |
| attention | axon | 3.374 | 0.029 | 27.649 | 48.065 | 55.891 | 7884 |
| attention | eager | 7.594 | 3.829 | 109.154 | 149.315 | 197.142 | 474552 |
| attention | compile | 2064.098 | 14908.347 | 190.451 | 256.601 | 329.466 | 694060 |
| attention | aoti | 7765.644 | 1.541 | 96.199 | 121.475 | 135.760 | 593280 |
| attention | ort | 12.476 | 0.817 | 46.775 | 63.832 | 73.451 | 57616 |
