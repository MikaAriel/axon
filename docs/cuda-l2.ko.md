# GPU 행렬 연산의 L2 우선 보관

지원하는 CUDA 장치에서 반복해 읽을 행렬에 [스트림 접근 정책](../src/cuda_l2.hpp)을 요청한다. 인접한 연산에 같은 정책이 남지 않도록 기존 속성을 읽고 연산을 제출한 후 바로 복원한다. 호출할 때 정책을 설정하고 복원하는 시간도 실행 비용에 포함된다. [장치별 측정 결과](../benchmarks/gpu-policy-20261227/l2/README.md)를 확인한 후 실제 반복 구간을 기준으로 적용한다.

## C++ 사용법

기본값은 비활성이다. 장치 번호를 지정한 `ArrayContext`에서 만든 GPU 상주 입력 두 개와 출력을 사용한다. 다음 예제는 한 계획에서만 L2 우선 보관을 요청한다. B의 열 수가 1이면 GEMV가 실행된다.

```cpp
#include <axon/array.hpp>

axon::ArrayPlan prepare_repeated_product(axon::ArrayContext& gpu,
                                         const axon::Array& a, const axon::Array& b,
                                         const axon::Array& out) {
    return gpu.prepare_matmul(a, b, out, axon::cuda_options::l2_window);
}
```

계획을 준비한 후 `plan.execute(a, b, out)`을 반복한다. 동일한 입력에서 플래그를 `0u`로 지정한 계획과 비교할 수 있다. 컨텍스트 전체의 기본값은 [ArrayOptions](../include/axon/array.hpp)의 `optimization_flags`에 `axon::cuda_options::l2_window`를 지정한다.

## 적용 범위와 원복

- GEMV는 A, GEMM은 B의 실제 실행 주소를 사용한다. 대상 입력의 첫 원소부터 마지막 원소까지의 바이트 범위를 지정한다. 입력 버퍼 수명과 소유권은 바뀌지 않는다.
- 계산 능력 8.0 미만, 장치가 지원 한도를 노출하지 않는 경우, Green Context, 그래프 캡처, 대상 피연산자가 매핑된 호스트 메모리인 경우에는 건너뛴다. 64 KiB 미만 또는 장치의 최대 윈도 크기를 넘는 범위에도 적용하지 않는다. 건너뛴 경우 기존 GPU 연산을 실행한다.
- 엔진은 공유 기본 컨텍스트의 L2 한도를 변경하거나 캐시 전체를 초기화하지 않는다. 시작 시 한도를 읽어 장치 용량과 범위 크기를 바탕으로 `hitRatio`를 정한다. 현재 한도가 0이면 장치 최대 용량으로 비율을 계산해 스트림 힌트만 요청한다. 실제로 확보한 공간이나 적중률은 달라질 수 있다.
- 제출이 예외로 끝나도 스트림 속성을 복원한다. 원복 자체가 실패하면 엔진은 이후 작업을 거부한다. 제출이 끝난 뒤 속성을 복원해도 이미 우선 보관된 캐시 라인은 남을 수 있다.

## 진단

`ArrayContext::diagnostics()`의 `cuda` 객체에서 확인한다.

| 항목 | 의미 |
|---|---|
| `l2_supported` | 이 엔진에서 스트림 정책을 시도할 수 있는지 여부 |
| `l2_limit_bytes` | 엔진 시작 시점 컨텍스트 한도 |
| `l2_capacity_bytes`, `l2_max_window_bytes` | 장치의 우선 보관 최대 용량과 접근 범위 상한 |
| `l2_windows`, `l2_skipped` | 정책을 적용해 제출하고 복원한 횟수와 요청을 건너뛴 횟수 |
| `l2_last_bytes` | 마지막으로 성공한 요청의 범위 크기 |

위 수치로 실제 L2 캐시 적중 횟수나 DRAM 접근량은 알 수 없다.

## 격리 시험

[시험 프로그램](../tests/cuda_l2_bench.cpp)은 전용 CUDA 컨텍스트를 생성한다. 이 컨텍스트 안에서만 L2 우선 보관 한도를 변경하고 각 측정 묶음이 끝날 때 원복한다. GPU가 다른 작업과 공유되면 실행 결과와 다른 작업의 지연에 영향을 줄 수 있다. 별도 프로세스에서 다른 작업이 없는 GPU 하나만 노출해 실행한다.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \\
  -DAXON_WITH_BULK=OFF -DAXON_WITH_CUDA=ON
cmake --build build --parallel 4 --target axon_cuda_l2_test axon_cuda_l2_bench
export CUDA_VISIBLE_DEVICES=0
./build/axon_cuda_l2_test
./build/axon_cuda_l2_bench --isolated 100 6 1024 > l2.csv
python3 tools/summarize_cuda_l2.py --input local=l2.csv > l2-summary.csv
```

`--isolated` 뒤의 값은 묶음당 측정 횟수, 블록 수, 정사각 행렬 한 변의 원소 수다. 값을 바꾸면 집계기에도 `--calls`, `--blocks`, `--side`로 같은 수를 지정한다. 시험 프로그램의 기본값은 200·4·1024다. 집계기의 기본값은 게시한 자료의 설정인 100·6·1024다. 장치가 정책을 지원하지 않거나 범위가 너무 크면 벤치마크는 종료 코드 77을 반환한다.
