# 자동 실행 설정

[Python 설치와 기본 API](python.ko.md) · [C++ RuntimePolicy](runtime-policy.ko.md) · [CUDA 버퍼](python-device.ko.md) · [패널 프로파일](../profiles/panels/)

## 사용자가 정하는 두 가지

같은 배열을 반복 계산할 때는 계획을 한 번 만들고 입력 배열의 내용을 갱신한다. 오른쪽 행렬의 값이 고정되는지와 예상 호출 횟수를 알려 주면 패킹 방식, 타일 크기, 행 간격, 선행 읽기 거리를 직접 지정할 필요가 없다.

```python
import axon
import numpy as np

a = np.ones((128, 128), dtype=np.float64)
b = np.eye(128, dtype=a.dtype)
rt = axon.Runtime()
w = rt.constant(b)
plan = rt.prepare_matmul(a, w, expected_calls=10000)

a.fill(2)
y = plan.execute()
np.testing.assert_array_equal(y, a)
print(rt.last_selection)
```

- `expected_calls`는 준비 비용을 나누어 계산하는 데 쓴다. 생략하면 1이다. `execute()`는 한 번 실행하고 같은 출력 배열을 돌려준다. 이전 결과를 계속 보관하려면 복사하거나 별도 슬롯을 준비한다.
- `rt.constant(b)`는 비어 있지 않은 2차원 NumPy `float32` 또는 `float64` 배열의 현재 값을 한 번 복사한다. 원본을 수정하거나 해제해도 값이 유지된다. 가중치를 갱신하면 새 상수와 계획을 만든다. 매번 달라지는 행렬은 `rt.prepare_matmul(a, b)`로 연결한다.
- 상수는 생성한 Runtime의 오른쪽 피연산자로 사용한다. `rt.prepare_chain([a, w, w])`와 `rt.prepare_slots([(a, w), (a, w)])`도 지원한다. 동일한 패킹 배치를 선택하면 상수 하나를 여러 계획이 공유한다. 입력 배열 변경은 실행 사이에만 한다. 같은 계획의 동시 실행은 금지한다.
- `rt.hardware_profile`로 CPU 기능, 허용 CPU, 코어 묶음, NUMA, 메모리 한도와 캐시 구조를 확인한다. VM에서는 게스트가 보는 정보다. 허용 CPU나 자원 한도를 변경했으면 새 Runtime을 준비한다.

## Python 행렬식 한 번 준비하기

같은 형상의 입력이 바뀌는 함수는 `Runtime.prepare`로 묶을 수 있다. 예제 행렬은 계산 가능한 값으로 초기화한다.

```python
import axon
import numpy as np

x = np.ones((128, 128), dtype=np.float32)
w = np.eye(128, dtype=x.dtype)
rt = axon.Runtime(device="auto")
live = rt.prepare(lambda x, w: (x @ w) @ w, x, w)
fixed = rt.prepare(lambda x, w: (x @ w) @ w, x, w,
                   constants=(1,), expected_calls=1000)

w *= 2
out = np.empty_like(x)
live(x, w, out=out)
np.testing.assert_array_equal(out, 4*x)
np.testing.assert_array_equal(fixed(x), x)
print(fixed.selection)
```

- CPython의 일반 함수에서 위치 인수와 왼쪽부터 실행하는 `@`만 허용한다. 함수 본문은 실행하지 않고 명령을 확인한다. `x @ (w @ w)`, 분기, 외부 변수, 덧셈, 사용하지 않은 인수는 거부한다. 모두 같은 네이티브 FP32 또는 FP64인 정렬된 C 연속 2차원 NumPy 배열을 쓴다.
- 기본값은 매번 모든 입력을 전달하는 방식이다. `constants`는 준비할 때 복사해 둘 인수의 0부터 시작하는 번호다. 호출 때는 나머지 인수만 원래 순서대로 전달한다. 변경되는 입력이 하나 이상 필요하다.
- `out=`을 생략하면 다음 호출에서 덮어쓸 수 있는 결과를 돌려준다. 장기 보관에는 별도 출력 배열을 쓴다. 실행 중에는 입력·출력을 수정하지 않는다. 동시 호출에는 호출자마다 별도 계획이 필요하다. CPU는 호출자의 배열을 직접 연결하고 출력과 겹치는 입력만 준비된 작업 배열에 복사한다. 동일한 입력 주소를 계속 쓸 때는 `prepare_chain`으로 직접 묶을 수 있다. [실행 계약과 복사량](python-boundary.ko.md)
- 기본 장치는 CPU다. `device="cuda"`는 CUDA 빌드와 사용 가능한 GPU가 필요하며 실패를 호출자에게 알린다. 반복되는 고정 가중치는 한 번만 올린다. 가변 인수 하나가 식에 여러 번 등장해도 호출당 한 번만 올린다. 서로 다른 인수는 예제 배열의 주소가 같아도 독립적으로 갱신한다. `selection["extra_uploads"]`는 주 입력 외에 갱신하는 인수 수다. 전송량은 `upload_bytes_per_call`, `download_bytes_per_call`로 확인한다. [CUDA 전송 방식과 프로파일](host-transfer.ko.md)
- `device="auto"`는 CPU 계획을 먼저 만든다. 예상 호출이 8회 미만이거나 프로파일 사용 중지, 지연 우선, 캐시 전용, 예산 부족 또는 CUDA 초기화 실패 시 CPU를 유지한다. 비교 가능한 경우 두 계획을 번갈아 4회씩 실행한다. 각각 준비 시간과 첫 실행 시간에 나머지 3회 중앙값 × (예상 횟수 − 1)을 더한다. GPU 예상 시간에는 최초 CUDA 컨텍스트 준비 또는 기존 컨텍스트 조회 비용도 한 번 포함한다. 이 값은 `cuda_context_ns`로 확인한다. 각 표본은 호스트 출력 전체를 FP64로 합산할 때까지 측정한다. 두 경로의 결과 전 원소를 매 쌍마다 비교한다. 불일치와 비유한 결과는 오류다. GPU 예상 시간이 5% 이상 짧으면 첫 가변 입력의 부호를 바꾼 사본으로 순서를 뒤집어 네 쌍을 더 측정한다. 두 구간 중 가장 느린 GPU 추정치가 가장 빠른 CPU 추정치보다 5% 이상 짧아야 GPU를 선택한다. 같은 계획과 기본 출력을 재사용한다. `selection["probe"]`에 확인한 쌍 수와 검증 상태를 기록한다. `prepare_ns`는 탐색과 채택하지 않은 계획의 준비까지 포함한다. 따로 표시한 예상 시간은 선택된 계획을 단독 준비하는 추정치다.
- 장치 비교는 일반 호스트 입력에 한정된다. `calibration_budget_bytes`는 시험 배열 및 페이지 단위 고정 버퍼를 제한하는 사전 검사다. CUDA 컨텍스트와 공급자 내부 메모리 등은 제외한다. 준비 시간 제한은 실행 사이에 확인하므로 이미 시작한 동기식 연산은 예산을 초과할 수 있다. 기한이 있거나 실시간 정책을 쓰면 고정 CPU 계획을 사용한다. [첫 준비와 재준비 실측](../benchmarks/execution-competition-20261227/selection.csv)

## 실행 정책

| `policy` | 준비 시 동작 |
|---|---|
| `auto` | 기본값. 일반 CPU 입력은 검토된 Python 프로파일을 먼저 확인한다. 일치하는 기록이 없으면 단일 호출은 직접 실행하고 반복 호출은 계획을 만든다. 고정 행렬과 GPU 상주 그래프는 반복 횟수와 예산에 따라 후보를 비교한다. |
| `latency` | 고정 행렬과 GPU 상주 그래프의 자동 탐색을 생략한다. 명시적으로 수집한 CPU 패널 기록은 표본 중 가장 긴 시간을 기준으로 평가한다. |
| `throughput` | 고정 행렬과 GPU 그래프는 평균 비용으로 비교한다. 일반 CPU 입력도 10,000회 이상을 예상하고 프로파일을 켠 경우 사용 가능한 공급자 비교를 허용한다. |
| `realtime` | 준비 단계에서 CPU 내장 계획과 버퍼를 고정한다. GPU, 실행 중 탐색, 신규 보정과 디스크 캐시를 사용하지 않는다. |

`provider`, `method`, `device`를 직접 지정하면 해당 제약을 우선하며 서로 충돌하는 설정은 거부한다. 일반 NumPy 입력의 기본 위치는 CPU다. 호스트와 장치 간 전송을 포함한 CPU·CUDA 비교는 `device="auto"`에서 진행한다. CPU 배치, 스케줄러 우선순위, BLAS 스레드 수는 런타임이 바꾸지 않는다.

## 고정 행렬의 실행 경로

1. CPU에서 실행할 수 있는 커널과 행렬 형상을 확인한다. `panel` 진단의 `sets_used`, `lines_per_set`, `conflict`는 원래 B의 행 간격과 L1D 구조로 계산한 추정치다. 실제 캐시 미스는 별도 카운터로 측정한다. 구조를 확인하지 못하면 세트 수 추정치는 0이다.
2. 동일 Runtime의 메모리 캐시, 검토된 공용 기록, 같은 부팅의 로컬 기록 순으로 조회한다. 하드웨어, 허용 CPU, OS 커널, AXON 빌드와 선택 코드, Python·NumPy, 정책, 호출 수, 형상, 정밀도, 바이트 단위 간격, 64바이트 내 시작 위치를 대조한다.
3. 일치하는 기록이 없으면 지원하는 2차원 입력에 한해 `auto`와 `throughput`은 1,000회부터 비교를 고려한다. 자동 비교 시 일반 경로의 예비 측정으로 10% 절감을 가정한 이득이 예상 탐색 비용보다 큰지도 확인한다. 이는 탐색 여부를 정하는 가정이다. `calibrate=True`로 요청하면 20회부터 수집할 수 있다.
4. 별도 입력과 출력으로 추가 패킹이 없는 `plain`, 기본 패킹, 6행 타일, AVX2·FMA FP64 128³ 전용 3×16 타일, 행 패딩, 2·4·8행 선행 읽기 중 사용 가능한 후보를 비교한다. 각 후보의 출력을 검증한다. 준비 시간과 회당 시간에 예상 횟수를 곱한 값을 더한다. 기본 정책은 중앙값을 사용한다. `plain`보다 5% 이상 짧고 대응 표본의 ⅔ 이상에서 이긴 후보만 채택한다. 전체 탐색 비용과 최초 상수 복사 비용은 이 비교식에 들어가지 않는다.
5. 측정이 불가능하거나 예산을 초과하면 기본 패킹을 사용한다. SIMD 패킹 지원이나 선택적 버퍼 공간이 없으면 원래 상수 복사본으로 계산한다. 같은 상수의 최신 패킹 하나를 보관하며 기존 계획이 참조하는 버퍼는 계속 유효하다.

`rt.last_selection`에서 `panel_variant`, `panel_reason`, `panel_reused`와 `prepare_ns`를 확인한다. `cache`는 일반 네이티브 계획 또는 GPU 그래프 선택 기록의 적중 여부다. `rt.panel_profile`은 마지막 준비에 사용된 CPU 패널 원자료의 복사본이다. 기록이 없으면 `None`이다. `clear_cache()`는 메모리 선택 기록, 상수의 패킹 참조와 유휴 블록을 정리한다. 기존 계획과 디스크 파일은 유지한다.

## 메모리와 기한

```python
rt = axon.Runtime(policy="realtime", memory_limit="64MiB", deadline_us=1000)
plan = rt.prepare_matmul(a, rt.constant(b))
try:
    result = plan.execute()
except TimeoutError:
    print(plan.timing)
print(rt.memory_stats())
```

- 메모리 한도는 양수 바이트 또는 `64MB`, `64MiB`처럼 입력한다. 두 표기는 모두 64 × 1024²바이트다. 설정값, 감지된 물리 메모리와 cgroup 한도 중 작은 값을 적용한다. 용량 전체를 시작 시 점유하지 않는다. 자동 풀은 준비 단계에서 정렬된 블록을 필요한 만큼 확보한다. 개수와 크기를 고정하려면 미리 만든 `axon.BufferPool`을 `pool=`로 전달한다.
- `memory_limit`은 AXON이 관리하는 호스트 예약량에 적용한다. 명시한 풀의 메타데이터, 출력, 상수, 패킹, 관리 대상 네이티브 작업 공간을 합산한다. 사용자 NumPy 배열, Python 객체, 외부 공급자의 내부 할당, 별도의 GPU 메모리는 따로 산정한다. `pool.stats(include_metadata=True)["managed_bytes"]`로 풀 예약량을 확인한다.
- 출력과 중간 배열을 우선 확보한다. 고정 풀의 필수 슬롯이 모두 사용 중이면 `BlockingIOError`, 필수 예약이 한도를 넘으면 `MemoryError`가 날 수 있다. 출력 슬라이스도 블록을 계속 점유한다. 반환 전까지 다른 계획에 빌려주지 않는다.
- `deadline_us`는 동기 실행을 시작할 때부터 완료 후 Python으로 복귀할 때까지 잰다. 기한에 도달하면 **출력이 기록된 상태에서** `TimeoutError`가 발생한다. `plan.timing`은 마지막 경과 시간과 누적 초과 횟수를 제공한다. CPU 그래프는 하위 계획 중 가장 짧은 양수 기한을 전체 실행에 적용한다. 실행 중인 커널을 중단하거나 마감 준수를 보장하지 않는다.
- CPU 패널 및 GPU 상주 그래프의 기본 탐색 시간은 50ms, 시험 배열 예산은 4MiB다. `prepare_budget_us`, `calibration_budget_bytes`로 조정한다. 동기 연산 사이에 시간을 확인하므로 이미 시작된 연산만큼 초과할 수 있다. 준비 전체 시간을 제한하는 기능과는 구분된다.

## GPU에 이미 있는 행렬

장치에 올린 배열의 행렬곱·전치·마스크 가중합은 [GPU 실측 프로파일](gpu-policy.ko.md)을 지정해 준비할 수 있다. 프로파일은 장치별로 만들고 계획을 준비할 때 한 번 선택한다.

```python
rt = axon.Runtime()
x = rt.cuda.upload(a)
weight = rt.cuda.upload(b)
graph = rt.prepare_chain([x, weight, weight], expected_calls=10000)
out_device = graph.execute()
print(rt.last_selection)
np.testing.assert_array_equal(out_device.to_host(), a)
```

같은 컨텍스트의 장치 배열을 `prepare_matmul`과 `prepare_chain`에 전달하면 출력을 GPU에 유지한다. CPU 배열과 장치 배열을 혼합하거나 다른 컨텍스트의 배열을 전달하면 거부한다. 장치 상주 계획에는 `deadline_us`와 실시간 정책을 적용할 수 없다.

기본 그래프 경로는 `chained`다. 반복 작업은 준비 시 별도의 장치 버퍼에서 CUDA Graph 재생과 비교한다. 최초 실행과 캡처 비용을 포함해 5% 이상 단축되고 짝 비교의 ⅔ 이상에서 이기면 `replay`를 선택한다. 사용자 입력과 출력을 보정에 쓰지 않는다. `graph_mode`와 `calibration_ns`로 확인할 수 있다. 결정은 해당 Runtime에만 보관한다. GPU 작업 공간과 드라이버의 내부 할당은 시험 배열 예산과 별도로 필요하다.

장치 상주 선형 연산은 `rt.prepare_linear(x, weight, bias)`로 준비한다. 반복되는 고정 B 배치에서 독립적인 CPU 작업을 겹칠 때는 `rt.prepare_gemm_pipeline(rows, b, async_capacity=batch)`로 호스트 전송 공간까지 미리 준비할 수 있다. [메모리 예산과 반올림 방식](gpu-policy.ko.md#선형-연산과-열별-bias)과 [GPU 프로파일 설치](gpu-admission.ko.md)를 참고한다.

### NumPy 입력이 매번 바뀔 때

한 행렬만 바뀌는 곱셈은 슬롯별로 입력·출력·중간 버퍼와 실행 계획을 준비할 수 있다. 아래 코드는 CUDA 빌드에서 일반 NumPy 입력을 받아 `(x @ w) @ w`를 계산한다.

```python
import axon
import numpy as np

rt = axon.Runtime()
x = np.ones((128, 128), dtype=np.float32)
w = rt.cuda.upload(np.eye(128, dtype=np.float32))
out = np.empty_like(x)
slot, = rt.prepare_cuda_slots([x, w, w], stage_host=True, mode="chained")
for i in range(10):
    x.fill(i)
    slot.execute(x, out=out)
    np.testing.assert_array_equal(out, x)
```

- NumPy 행렬 한 개는 형상과 자료형을 지정한다. 준비할 때 이 행렬의 값을 읽지 않는다. 나머지는 같은 CUDA 컨텍스트의 `DeviceArray`여야 한다. `[w, x]`에서 x의 형상을 `(K, 1)`로 두면 행렬·벡터 곱이 된다.
- `stage_host=True`는 슬롯당 입력·출력용 페이지 고정 메모리를 한 번씩 준비한다. NumPy와 이 버퍼 사이의 CPU 복사 시간은 호출 시간에 들어간다. 노드의 `host_copy_bytes`에는 호스트 양 끝의 스테이징 복사가 포함되지 않는다. `rt.last_selection["staging_bytes_per_slot"]`은 데이터 크기다. 실제 예약량은 페이지 단위로 올림하며 `rt.cuda.diagnostics()`에서 확인한다. 이미 `rt.cuda.pinned()`로 만든 입력과 출력을 사용하면 기본값 `False`를 유지한다.
- 입력과 출력은 연속된 네이티브 FP32 또는 FP64 2차원 NumPy 배열이어야 한다. `slot.execute(x)`는 별도 호스트 결과를 돌려준다. GPU에서 이어서 처리하려면 `with slot.borrow(x) as y:` 안에서 y를 소비하고 모든 작업을 완료한다. 다음 호출이 y를 덮어쓴다. 같은 슬롯은 동시에 사용할 수 없다.
- `slots=2`는 별도 버퍼와 계획을 두 개 만든다. Python 호출은 동기식이다. 사용자가 슬롯을 지정하고, 공유 행렬은 모든 사용자가 끝난 뒤에만 갱신한다. 형상·장치·행렬 순서가 바뀌면 슬롯을 다시 만든다. `expected_calls`는 슬롯당 예상 호출 횟수다. `mode="auto"`에서 첫 슬롯의 선택을 나머지 슬롯도 쓴다. 명시적 `staged`, `chained`, `replay`는 자동 탐색을 생략한다.
- `prepare_chain()`의 선택 기록이 적중해도 새 계획을 만든다. 같은 주소로 반복할 때는 기존 계획 또는 슬롯을 유지한다. `clear_cache()`는 살아 있는 계획에 영향을 주지 않는다.

### 단일 대기와 프레임 묶음

`stage_host=True`인 `chained` 및 `replay` 슬롯은 업로드, 전체 연산, 다운로드를 같은 스트림에 순서대로 제출한다. CPU는 마지막에만 완료를 기다린다. `replay`는 GPU 연산만 캡처하므로 `borrow`에서 이전 호스트 출력을 덮어쓰지 않는다. `slot.diagnostics()`의 `host_exchanges`, `upload_bytes`, `download_bytes`로 완료된 프레임과 전송량을 확인한다.

```python
frames = np.stack([x, x + 1, x + 2])
outputs = np.empty_like(frames)
slot.execute_batch(frames, out=outputs)
np.testing.assert_array_equal(outputs, frames)
```

배치는 3차원 C 연속 배열을 받고 입력과 출력이 겹치면 거부한다. 반복문은 네이티브에서 실행하며 프레임마다 한 번 기다린다. 중간에 실패하면 앞서 쓴 프레임이 남을 수 있다. 비동기 전송이 필요한 단일 행렬곱은 `prepare_gemm_pipeline`을 사용한다. [장치별 비교 및 재현](../benchmarks/execution-competition-20261227/)

### CUDA 준비 비용

`rt.last_selection`에서 `context_ns`는 준비 중 컨텍스트를 가져온 시간, `validation_ns`는 검증 계획 생성 시간, `binding_ns`는 별도 최종 계획 생성 시간이다. 검증 계획을 그대로 반환하면 `binding_ns`는 0이다. `calibration_ns`에는 검증 계획 해제, 시험 배열 할당, 시험 계획 생성, 첫 실행, 재생을 위한 캡처 시도와 그 외 시험 실행이 포함된다. `trial_capture_ns`는 캡처를 시도한 두 번째 호출 전체의 시간이다. 슬롯의 첫 자동 선택은 `first_binding`에 있다.

`Runtime(defer_cuda_retry=True)`는 보정 시간 초과 직후 같은 조건에서 다음 자동 탐색을 한 번 생략하고 `retry_deferred`로 기록한다. 다음 준비부터 다시 시도한다. `budget_stage`는 시간 초과를 확인한 단계다. 기본값은 즉시 재시도다. 명시적 보정과 캐시 비활성화 시에는 보류하지 않는다. 이 옵션은 이미 시작한 동기 호출을 중단하거나 최초 준비 시간을 제한하지 않는다.

### Python 고정 B 배치

`rt.prepare_gemm_pipeline(rows, fixed_b, slots=2)`로 연속 FP32 배치용 전송 버퍼와 작업 공간을 준비한다. `plan.execute(batch, out=out)`은 모든 결과가 준비되면 반환한다. CPU 작업과 겹치려면 `ticket = plan.submit(batch, out=out)` 후 `ticket.wait()`로 결과를 받는다. [배치 수명과 메모리 예산](gpu-policy.ko.md#입력이-바뀌는-배치)을 참고한다.

### C++ 고정 B 배치

`AXON_WITH_CUDA=ON`으로 빌드하고 `axon::runtime`을 링크한다. 실험용 [CudaGemmPipeline](../include/axon/cuda_pipeline.hpp)은 행 우선 FP32 입력 여러 개에 같은 B를 곱한다. 아래 예제에서 `b`, `inputs`, `outputs`는 각각 K×N, batch×M×K, batch×M×N개의 원소가 있는 연속 호스트 배열이다.

```cpp
#include <axon/cuda_pipeline.hpp>
using Pipeline = axon::experimental::CudaGemmPipeline;
// device, m, k, n and memory_limit_bytes are supplied by the application.
Pipeline plan(device, m, k, n, b, 2, memory_limit_bytes);
plan.run(inputs, outputs);
```

두 슬롯이면 다음 입력 전송과 현재 곱셈을 별도 스트림에 제출한다. 출력 복사가 끝난 슬롯만 재사용하며 `run`은 배치 전체가 끝나면 반환한다. 한 슬롯을 지정하면 직렬로 처리한다. `Pipeline::required_bytes(m,k,n,2)`는 AXON이 요청하는 장치·고정 버퍼, 작업 공간 및 최초 B 복사용 공간을 합한 값이다. 호스트 원본, 드라이버와 라이브러리 내부 할당은 별도다. B의 내용은 생성 시 복사하므로 변경 시 계획을 다시 만든다.

한 계획을 여러 스레드가 동시에 실행하거나 입력과 출력을 겹치게 지정할 수 없다. 실행 오류 시 배치 출력을 폐기한다. 스트림 완료 확인까지 실패하면 내부 버퍼는 프로세스 종료까지 격리될 수 있다. 손상된 컨텍스트에서는 자동 재시도하지 않는다.

## 프로파일 만들기와 저장

[장치별 패널 측정 기록](../benchmarks/panels/)은 `python3 tools/profile_catalog.py --kind panel --json`으로 조회할 수 있다. [재실행 결과](../benchmarks/auto-fleet-20261227/)에서 기록별 선택과 출력 검증을 확인할 수 있다. Linux AArch64에서 CPU 식별자가 비어 있으면 일반 Python 프로파일과 같은 방식으로 ACPI 정보와 허용 CPU 목록을 확인한다. 식별에 실패하면 장치 간 선택 기록을 재사용하지 않는다.

기본은 메모리 캐시다. 재시작 후 같은 부팅에서 재사용하려면 소유자만 쓸 수 있는 디렉터리를 만들고 `axon.Runtime(cache_directory=경로, calibrate=True)`로 준비한다. `panel-<키 해시>.json`이 생성된다. `cache_only=True`는 새 탐색을 막는다. `profile="off"`는 Python 프로파일과 새 패널·상주 그래프 자동 비교를 끈다. 사용자가 명시적으로 요청한 일반 CPU 공급자 보정은 별도다.

공유용 원자료는 [수집 도구](../tools/panel_profile.py)로 만든다. 같은 빌드와 같은 허용 CPU에서 각각 다른 부팅에 한 번씩 아래 명령을 실행한다. 파일 이름을 매번 바꾼다. 수집기는 64바이트 정렬 정사각 행렬을 사용한다. 다른 배치는 실제 앱의 `rt.panel_profile`을 JSON으로 저장할 수 있다.

```bash
python3 tools/panel_profile.py collect --side 128 --precision 64 --calls 10000 --output boot1.json
python3 tools/panel_profile.py check boot1.json
```

세 부팅에서 조건과 후보, 선택이 일치하면 정책을 생성하고 같은 순서의 원자료로 다시 계산한다.

```bash
python3 tools/panel_profile.py review boot1.json boot2.json boot3.json --directory profiles/panels
policy="profiles/panels/키해시.json"
python3 tools/panel_profile.py verify --policy "$policy" boot1.json boot2.json boot3.json
export AXON_PANEL_PROFILE_DIR="$PWD/profiles/panels"
```

`policy` 값은 검토 명령이 출력한 파일 경로로 바꾼다. 배포 환경에서는 `_axon_policy.py` 옆의 `axon-panel-policies/`에도 검토 파일을 둘 수 있다. 핑거프린트와 재계산은 파일 일관성을 검사한다. 출처를 신뢰할 수 있는 자료만 설치한다. 단일 부팅에 수집한 기록은 공유 정책으로 자동 승격되지 않는다.
