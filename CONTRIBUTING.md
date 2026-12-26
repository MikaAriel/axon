# Contributing to AXON

AXON is a Linux-first C++23 runtime for memory management, numerical computing and data transport. Contributions that improve correctness, portability, reproducibility and measurable performance are welcome.

## Getting started

1. Fork the repository and create a focused branch from `main`.
2. Build and test the relevant feature combination. A CPU-only build is a useful first check:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
```

On memory-constrained devices, keep parallel builds low. Record the exact compiler, architecture (including 32-bit vs 64-bit), CMake options, and dependency versions. See [embedded runtime](docs/embedded-runtime.ko.md), [numeric kernels](docs/numeric-kernels.ko.md), and [local pipeline](docs/local-pipeline.ko.md).

## Changes and evidence

- Keep a pull request focused. Preserve public interfaces or document any intentional compatibility change.
- Add a regression test for bug fixes. Include the exact test command and result, including failures or skipped cases.
- For performance changes, compare the same workload, precision, hardware, compiler flags, and concurrency. Report correctness, sample count, median and tail latency (such as p95/p99), throughput, and memory where relevant. Distinguish measured results from estimates and emulator results from physical-device results.
- Do not assume a CPU instruction set, optional provider, GPU, or real-time scheduler is available on every system. Check capabilities and provide a clear fallback.
- Avoid committing build output, credentials, private data, or proprietary workloads. Use small synthetic reproducible inputs when possible.

Use a [bug report or feature request](https://github.com/MikaAriel/axon/issues/new/choose) for proposed changes. Contributions to this repository are distributed under its [MIT license](LICENSE).

## 한국어 안내

버그 수정은 재현 절차와 회귀 시험을, 성능 개선은 같은 조건에서 측정한 기준값·변경값·정확도·지연시간·메모리 사용량을 함께 남겨주세요. ARM32, ARM64, x86 및 선택 빌드의 차이도 명확히 구분해 주세요.
