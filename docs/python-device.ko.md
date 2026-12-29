# Python에서 CUDA 메모리와 행렬 그래프 사용하기

[Python 연동](python.ko.md) · [배열 API](../include/axon/array.hpp) · [실행 그래프](../include/axon/task/graph.hpp)

CUDA를 활성화한 Python 빌드에서 `Runtime.cuda`를 처음 읽으면 `cuda_ordinal`로 지정한 장치에 연결한다. 기본은 0번이다. 같은 Runtime의 명시적 CUDA 계획과 장치 배열은 이 컨텍스트를 공유한다. 실시간 CPU 모드에서는 접근할 수 없다. 드라이버 또는 장치가 없으면 예외가 발생한다.

## 장치 선택을 재사용하기

`ArrayContext::prepare_tuned`는 같은 배치의 합성 호스트 버퍼로 두 구간을 비교한다. 각 구간은 장치마다 첫 호출과 `tune_rounds`회 실행을 포함한다. 두 번째 구간은 순서를 바꾸고 입력과 고정 가중치를 새로 만든다. 모든 호출의 동기화와 출력 전체 FP64 합산까지 재고, 결과 전 원소를 쌍마다 검사한다. 지연 모드는 최댓값, 나머지는 상위 중앙값을 쓴다. 두 구간 모두 같은 장치를 지지해야 전환한다. 의견이 다르면 기존 장치를 유지하고 최초 비교에서는 CPU를 유지한다. 실행 중 지연 피드백은 합산 시간을 제외한다.

`placement_evidence`는 기본 호스트, 고정 장치, 비용 추정, 실측과 저장된 비교를 구분한다. `validation_agrees`는 두 구간의 일치 여부다. `validation_ns`는 전체 `calibration_ns`에 포함되며 캐시 사용 시 둘 다 0이다. 이 비교는 준비된 두 계획을 재사용한다. 애플리케이션의 독립 프로세스 총시간은 따로 측정한다.

`Runtime(device="auto")`는 예상 호출 횟수와 현재 스레드의 허용 CPU 집합이 같으면 같은 비교 컨텍스트를 재사용한다. 컨텍스트는 입력과 출력의 크기, 정렬, 행 간격, 고정 메모리 여부 등을 기준으로 최대 64개 레이아웃의 측정값을 보관한다. 같은 조건의 배열을 다시 연결할 때는 기존 측정을 사용한다. 실행 중 관측한 지연이 재측정 조건을 충족하면 이후 계획을 준비할 때 갱신할 수 있다. 이미 받은 계획의 장치는 유지된다.

C++의 `ArrayContext::prepare_tuned`는 기록이 없을 때 비교한다. 측정을 강제하려면 `tune`을 사용한다. Python에서 `plan.diagnostics()`의 `calibration_revision`과 `calibration_rounds`로 측정 상태를 확인한다. `prepare_budget_us`와 `calibration_budget_bytes`는 장치 비교에도 적용된다. 장치 비교에 필요한 예산이 부족하면 준비가 실패한다. `cache_only=True`와 자동 장치 비교는 함께 사용할 수 없다.

`cuda_ordinal`은 현재 프로세스에 보이는 CUDA 장치 번호다. GPU마다 Runtime을 따로 만든다. 같은 이름을 가진 GPU도 측정값을 공유하지 않는다. `tune_rounds`는 3~101 사이의 정수이고 기본은 7이다. `tune_kernels=True`이면 장치 비교의 CPU 후보에서도 내장 커널을 비교할 수 있다.

```python
import json
import axon
import numpy as np

rt = axon.Runtime(device="auto", cuda_ordinal=0, tune_rounds=5)
a = np.eye(128, dtype=np.float32)
out = np.empty_like(a)
for _ in range(2):
    plan = rt.prepare_matmul(a, a, out=out, expected_calls=1000)
    info = json.loads(plan.diagnostics())
    print(rt.last_selection["cache"], info["calibration_action"],
          info["calibration_ns"], info["numeric_plan_reused"])
    np.testing.assert_array_equal(plan.execute(), a)
```

- `calibration_action`은 첫 비교 `measured`, 기존 선택 사용 `reused`, 조건·부하로 갱신한 `refreshed`, 강제 비교 `forced`, 비교하지 않은 `none`을 구분한다. `calibration_ns`는 이번 준비에서 실제 비교에 쓴 시간이다. `numeric_plan_reused`는 비교할 때 준비한 CPU 계획을 최종 실행에 사용하는지 나타낸다. 첫 비교에서도 참일 수 있다.
- 입력을 보관하지 않는 행렬곱 계획 중 별도 작업 공간이 필요 없는 계획을 캐시에 보관한다. CPU 집합, 부동소수점 반올림, BLAS 환경이나 라이브러리 파일 정보가 달라지면 일치 여부를 다시 확인한다. `rt.clear_cache()`는 이미 연결한 실행 계획과 명시적 CUDA 버퍼의 수명을 유지한다.
- C++의 `ctx.prepare_tuned(options, a, b, out, bulk, ordinal, rounds, force)`와 C의 `axon_array_prepare_tuned`는 마지막 인자가 참이면 측정을 강제하고 해당 결과를 바로 연결한다. C++에서 자동 컨텍스트의 첫 고정 호스트 할당은 기본 GPU에 연결할 수 있다. 0번 이외의 장치에서 사용하려면 먼저 `ctx.stream(ordinal)`을 호출해 그 장치를 초기화한다.
- 기본 4 MiB는 보정용 예산이다. FP32 1024×1024 행렬과 길이 1024 벡터를 비교하려면 입력과 두 출력만으로 4 MiB + 12 KiB가 필요하다. 자동 비교 예산을 명시적으로 조정하거나 장치를 직접 지정한다. `prepare_budget_us`는 비교 단계 사이에서 확인하며 진행 중인 드라이버 초기화나 라이브러리 호출을 중단하지 않는다.

[장치 선택 및 CPU 커널 시험](../benchmarks/acceleration-20261227/) · [CUDA 연산 연결](cuda-engine.ko.md)

## 데이터를 어디에 둘지 선택하기

| 경로 | 반복 실행 때 일어나는 전송 | 적합한 경우 |
| --- | --- | --- |
| 일반 NumPy 배열 또는 `BufferPool` 출력 | 고정 버퍼와의 복사, 입력 업로드, 결과 다운로드 | 기존 NumPy 코드를 그대로 연결 |
| `rt.cuda.pinned`로 만든 배열 | 입력 업로드, 결과 다운로드 | CPU가 매번 원본을 채우고 결과를 읽음 |
| `rt.cuda.upload`와 `rt.cuda.empty`로 만든 장치 배열 | 장치 배열끼리 계산하는 동안 호스트 전송 없음 | 여러 연산이 입력이나 중간 결과를 공유 |

고정 호스트 메모리는 시스템에서 잠긴 물리 메모리를 사용한다. 자주 쓰는 입출력에 필요한 만큼만 확보하고 재사용한다. 일반 메모리와 고정 메모리 사이의 속도 차이는 장치와 작업 크기에 따라 달라진다.

## NumPy 입력을 매번 변경할 때

```python
import axon
import numpy as np

rt = axon.Runtime(device="cuda")
ctx = rt.cuda
a = ctx.pinned((32, 16))
b = ctx.pinned((16, 8))
out = ctx.pinned((32, 8))
a.fill(1)
b.fill(2)
plan = rt.prepare_matmul(a, b, out=out)
plan.execute()
np.testing.assert_array_equal(out, 32)
b.fill(3)
plan.execute()
np.testing.assert_array_equal(out, 48)
```

`pinned`는 0으로 초기화한 NumPy 배열을 반환한다. 같은 컨텍스트에 속한 원본 및 연속된 전체 행 슬라이스에는 고정 메모리 경로가 적용된다. 다른 컨텍스트나 열 수·자료형이 바뀐 뷰는 일반 호스트 배열로 처리할 수 있다. 입력과 출력은 별도 할당을 사용한다. 같은 할당의 서로 다른 행이라도 읽기와 쓰기가 겹치면 사용 중으로 처리될 수 있다.

`device="auto"`는 별도의 비교 컨텍스트에서 일반 호스트 입출력을 포함해 CPU와 CUDA를 평가한다. 명시적인 장치 배열과 그래프에는 사용하지 않는다.

## 장치에 데이터를 유지할 때

```python
import axon
import numpy as np

rt = axon.Runtime(device="cuda")
ctx = rt.cuda
a = np.ones((32, 16), dtype=np.float32)
b = np.ones((16, 8), dtype=np.float32)
x = ctx.upload(a)
y = ctx.upload(b)
z = ctx.empty((32, 8), dtype=np.float32)
plan = ctx.prepare_matmul(x, y, out=z)
plan.execute()
b.fill(2)
y.copy_from(b)
plan.execute()
host = ctx.pinned(z.shape, dtype=z.dtype)
z.to_host(out=host)
np.testing.assert_array_equal(host, a @ b)
```

- 장치 배열은 2차원이며 네이티브 `float32`와 `float64`를 지원한다. 기본은 `float32`다. NumPy 입력과 출력은 정렬된 C 연속 배열이어야 한다.
- `upload`는 그 시점의 데이터를 복사한다. 이후 원본이 바뀌면 `copy_from`으로 갱신한다. `empty`로 확보한 장치 메모리는 첫 쓰기가 성공한 뒤에만 읽을 수 있다.
- `plan.execute()`는 결과를 장치에 남기고 `plan.out`을 반환한다. `to_host()`는 새 NumPy 배열을 반환하고 `to_host(out=...)`은 전달한 배열에 쓴다. 둘 다 복사 완료까지 기다린다.
- 호출이 끝나기 전에 다른 스레드에서 NumPy 입력을 변경하거나 출력을 읽지 않는다. 배열 또는 원본 버퍼를 강제로 재할당하지 않는다. 장치 작업이 같은 메모리에 동시에 쓰려고 하면 `BlockingIOError`가 발생할 수 있다.

## 중간 결과가 필요 없는 행렬 연쇄

```python
c = ctx.upload(np.eye(8, dtype=np.float32))
chain = ctx.graph([x, y, c])
result = chain.execute()                 # (x @ y) @ c
np.testing.assert_array_equal(result.to_host(), a @ b)

other = ctx.upload(b * 2)
alt = ctx.empty(result.shape, result.dtype)
chain.execute(inputs=[x, other, c], out=alt)
np.testing.assert_array_equal(alt.to_host(), a @ (b * 2))
assert chain.execute() is result         # 처음 연결한 배열 사용
```

`ctx.graph`는 왼쪽부터 차례로 곱한다. 중간 배열은 그래프 내부에서만 사용하고 같은 크기의 저장 공간을 재사용한다. CUDA는 입력과 출력 주소가 안정되면 그래프 기록과 재생을 시도한다. 기록이 지원되지 않으면 연산들을 같은 스트림에 순서대로 제출한다. 각 단계의 결과가 필요하면 기존 `axon.graph`와 호스트 계획을 사용하거나 별도의 장치 계획을 연결한다.

장치 계획과 그래프의 `execute(inputs=..., out=...)`은 해당 호출에서만 대체 배열을 사용한다. 입력 개수, 각 배열의 컨텍스트·크기·자료형, 출력과 입력의 중복을 실행 전에 검사한다. 대체 입력은 전체 목록으로 제공한다. 기존 장치 주소에 `copy_from`으로 새 값을 넣으면 재생에 필요한 주소를 유지할 수 있다. 계획과 그래프가 참조하는 장치 저장 공간은 원본 Python 변수가 사라져도 유지된다.

## 전송량과 그래프 상태 확인하기

```python
import json

print(json.loads(ctx.diagnostics()))
print(json.loads(plan.diagnostics()))
print(json.loads(chain.diagnostics()))
```

컨텍스트는 누적 전송 바이트와 고정 메모리·장치 메모리의 예약량 및 최고 사용량을 제공한다. 계획의 `h2d_bytes`, `d2h_bytes`, `host_copy_bytes`는 해당 계획 실행 중의 전송량이다. 별도로 호출한 `upload`, `copy_from`, `to_host`는 컨텍스트에서 집계한다. 그래프는 `intermediate_bytes`, `captures`, `replay_calls`, `capture_failures`, `chained_calls`를 기록한다. CPU에서 매번 결과를 소비한다면 `to_host`까지 포함해 지연 시간을 측정한다.

## cuBLAS 직접 실행과 같은 조건으로 비교하기

[CUDA 비교 도구](../tools/benchmark_cuda_reference.py)는 준비된 AXON C 배열 계획과 cuBLAS의 FP32 SGEMM을 비교한다. Linux의 CUDA 활성화 빌드 디렉터리에 Python 확장, `libaxon_runtime_c.so`, `CMakeCache.txt`가 필요하다. 로컬의 `c++`와 해당 빌드의 CUDA SDK 헤더 및 라이브러리로 [측정 어댑터](../tools/cuda_reference.cpp)를 임시 디렉터리에 컴파일한다. 외부 다운로드는 없다.

```bash
export PYTHONPATH="$AXON_BUILD"
python3 -B tools/benchmark_cuda_reference.py --shape 17 23 13 --quick
python3 -B tools/benchmark_cuda_reference.py --shape 256 256 256 --pairs 100 --json > cuda-reference.json
python3 -B tools/benchmark_cuda_reference.py --check cuda-reference.json
AXON_TEST_CUDA_REFERENCE=1 python3 -B tests/python_device_test.py \
  DeviceTests.test_direct_cublas_control DeviceTests.test_direct_cublas_hardware
```

- `--shape M K N`은 (M,K)와 (K,N) 행렬을 사용한다. 크기는 1~1,024이고 SGEMM에 맞춰 N은 2 이상이어야 한다. 첫 번째로 보이는 CUDA 장치를 쓴다. 특정 GPU는 프로세스 시작 전에 `CUDA_VISIBLE_DEVICES`로 고른다. `--quick`은 동작 확인용 2쌍이다.
- `resident`는 AXON이 소유한 장치 입출력 버퍼를 공유한다. `pinned`는 고정 호스트 입출력 버퍼를 공유하고, 매 실행마다 두 입력을 업로드하고 결과를 다운로드한다. 양쪽 모두 같은 AXON CUDA 스트림에서 같은 크기의 작업 공간과 `CUBLAS_PEDANTIC_MATH`를 쓴다. 호출마다 동일한 이벤트 조회 한도를 적용하고 완료될 때까지 기다린다. `waits`는 경로별 예열 3회까지 포함한 조회 성공·차단 API 호출 횟수다.
- `axon_host_ns`와 `cublas_host_ns`는 C++ 시계로 잰 제출부터 동기 완료까지의 시간이다. Python 호출 경계, 초기화, 결과 검사용 복사와 검증은 제외한다. A는 AXON, B는 직접 cuBLAS다. AB와 BA 쌍 수를 맞춰 섞는다. `paired_axon_over_cublas`는 쌍별 A 시간 / B 시간 비율의 중앙값이다. 1보다 크면 AXON이 더 오래 걸렸다.
- `cublas_stream_ns`는 별도의 직접 실행에서 CUDA 이벤트로 잰 스트림 구간이다. 고정 호스트 경로에서는 양방향 전송도 포함한다. 동기 반환하는 AXON API 내부에서 완료 대기 직전에 이벤트를 넣을 수 없어 AXON의 독립적인 커널 시간은 제공하지 않는다. 비교에는 양쪽의 호스트 시간을 쓴다.
- 매번 출력을 초기화하고 작은 정수 입력의 FP64 참조 계산과 모든 원소를 대조한다. JSON에 개별 소요 시간, 장치, 라이브러리 버전, 빌드 정보, 전송량과 실행 순서를 보존한다. `--check`는 GPU 없이도 기록의 일관성을 검증한다.
