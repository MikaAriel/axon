# Python에서 AXON 사용하기

[README 예제](../README.md#python과-numpy-연동) · [자동 실행과 고정 행렬](automatic-runtime.ko.md) · [수치 커널](numeric-kernels.ko.md) · [성능 비교 도구](../tools/benchmark_python.py)

Python이 입력을 준비하고 C++이 배열 단위로 계산한다. CPython 확장 모듈은 NumPy의 C API로 자료형, 크기, 정렬, 메모리 배치와 쓰기 권한을 확인한다. 지원하는 CPU 배열은 변환이나 중간 복사 없이 같은 프로세스에서 읽고 쓴다. 행렬·벡터 곱, 행렬곱, 1차원 FFT를 지원한다. CUDA 빌드는 행렬곱의 장치 선택과 전송 비용 측정도 지원한다.

## 빌드와 설치

Linux에서 내장 CPU 연산만 사용한다면 [pip 설치와 격리 환경 검증](install-python.ko.md)을 참고한다. 외부 공급자 또는 CUDA를 사용하려면 아래와 같이 빌드한다.

CPython 3.10 이상, 같은 버전의 개발 헤더, NumPy가 필요하다. 가상 환경을 사용한다면 먼저 활성화한다. 기본 빌드에서는 `AXON_WITH_PYTHON=OFF`다. 확장 모듈은 C++ 런타임에 직접 연결하므로 `AXON_WITH_RUNTIME_C`를 꺼도 사용할 수 있다.

```bash
cmake -S . -B build-python -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_PYTHON=ON -DPython3_EXECUTABLE="$(command -v python3)" \
  -DAXON_WITH_BULK=OFF -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_TESTING=ON
cmake --build build-python --parallel 2
ctest --test-dir build-python -R '^(python.*|profile_catalog|sdk_installed)$' --output-on-failure
cmake --install build-python --prefix "$PWD/build-python/sdk"
export PYTHONPATH="$PWD/build-python/sdk/lib${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import axon; print(axon.__file__, axon.math_build_id)'
```

개발 중에는 `PYTHONPATH`를 빌드 디렉터리로 지정해도 된다. 배포 시에는 같은 빌드의 `axon.*.so`, `libaxon_math.so`, `_axon_policy.py`, `_axon_planner.py`, `_axon_panels.py`, `_axon_resident.py`, `_axon_environment.py`를 함께 둔다. CUDA 빌드는 대상 장비의 로더에서 cuBLAS와 cuFFT를 찾을 수 있어야 한다. 확장 모듈은 가져오기 시점에 수학 라이브러리의 빌드 ID를 확인한다. 서로 다른 Python 버전이나 CPU 아키텍처에는 각 환경에 맞게 빌드한다.

## 입력과 출력

`axon.matmul(a, b, out=None)`은 내장 CPU 커널을 사용한다. `out`을 생략하면 결과 배열을 만들고, 지정하면 그 배열에 쓰고 그대로 반환한다. 아래에서 B는 일괄 처리할 행렬의 개수다.

| a | b | out |
|---|---|---|
| (M, K) | (K,) | (M,) |
| (M, K) | (K, N) | (M, N) |
| (B, M, K) | (K,) | (B, M) |
| (B, M, K) | (K, N) | (B, M, N) |
| (B, M, K) | (B, K, N) | (B, M, N) |

- 모든 배열은 같은 자료형의 일반 `numpy.ndarray`여야 한다. 네이티브 바이트 순서의 `float32`와 `float64`, 양수인 각 차원, 자료형에 맞는 정렬과 C 연속 배치가 필요하다. 마스크 배열과 같은 하위 클래스는 거부한다.
- 왼쪽과 오른쪽 입력은 메모리를 공유해도 된다. 출력은 쓰기 가능해야 하며 두 입력과 겹치면 안 된다. 형식 변환이 필요하면 호출자가 반복 구간에 들어가기 전에 수행한다.
- 오른쪽 입력이 공통이면 왼쪽 행렬을 (B×M, K)로 해석해 한 번 계산한다. 양쪽이 모두 3차원이면 C++에서 대응하는 쌍을 순서대로 실행한다. 두 경우 모두 한 번의 Python 호출로 처리한다.

## 반복 계산과 고정 풀

```python
import numpy as np
import axon

pool = axon.BufferPool(block_bytes=4096, slots=2)
a = np.ones((4, 256, 3), dtype=np.float32)
x = np.array([1, 2, 3], dtype=np.float32)
out = pool.empty((4, 256), dtype=np.float32)
plan = axon.prepare_matmul(a, x, out=out)
print(plan.provider, plan.kernel)

for weight in (1, 2, 3):
    x[0] = weight
    plan.execute()
    np.testing.assert_array_equal(out, a @ x)
print(pool.stats())
```

`prepare_matmul(a, b, out=None, *, provider="axon")`은 모듈을 가져올 때 하드웨어 식별용으로 초기화한 기본 CPU 런타임을 재사용한다. 준비한 계획은 입력과 출력 배열을 강하게 참조한다. 이후 호출은 그 배열의 현재 값을 읽는다. 변수에 다른 배열을 대입해도 기존 계획은 바뀌지 않는다. 새 배열에는 새 계획을 만든다. `out`을 생략하면 준비 시 한 번 확보하며 `plan.out`으로 접근한다.

기본 제공자는 내장 AXON이다. `provider="auto"`는 빌드 및 실행 환경에서 제공되는 후보를 비교할 수 있다. `"openblas"` 또는 `"onemkl"`은 해당 [수치 모듈](numeric-kernels.ko.md)을 명시적으로 요구한다. 모듈 파일과 종속 라이브러리를 별도로 배포해야 한다. 선택 결과는 `plan.provider`, `plan.kernel`에 표시된다. 실행 중 다시 보정하지 않는다.

`BufferPool(block_bytes, slots, budget_bytes=None)`은 [AXON 메모리 풀](../include/axon/memory/pool.hpp)에 64바이트 경계로 맞춘 고정 블록을 미리 확보한다. `budget_bytes`는 풀의 네이티브 메타데이터를 포함한 예산이다. `empty(shape, dtype="float32")`는 0으로 초기화된 블록을 빌려 NumPy 배열로 반환한다. 한도는 요청한 `block_bytes`다. 배열을 새로 빌릴 때 Python 객체와 배열 헤더는 생성된다. 반복 구간에서는 같은 배열을 재사용한다.

마지막 배열, 슬라이스, 실행 계획, 그래프가 참조를 놓으면 블록이 풀로 돌아간다. 풀이 가득 차면 대기나 자동 확장 없이 `BlockingIOError`가 발생한다. `pool.stats()`의 `free_slots`, `in_use_blocks`, `misses`, `growths`로 확인할 수 있다.

## 여러 연산을 한 번에 실행하기

```python
import numpy as np
import axon

a = np.arange(12, dtype=np.float32).reshape(3, 4)
b = np.ones((4, 2), dtype=np.float32)
x = np.array([1, 2], dtype=np.float32)
first = axon.prepare_matmul(a, b)
last = axon.prepare_matmul(first.out, x)
graph = axon.graph([first, last])
np.testing.assert_array_equal(graph.execute(), (a @ b) @ x)
```

`graph(plans)`는 선언한 순서를 고정한다. 앞 단계의 출력 배열을 다음 단계의 입력으로 지정해 연결한다. 독립적인 작업도 같은 목록에 넣을 수 있다. `graph.execute()`는 모든 단계의 버퍼를 먼저 검사하고, GIL을 한 번 해제한 뒤 C++에서 순차 실행한다. 중간 결과는 각 계획의 `out`에 남고 마지막 결과를 반환한다. 병렬 스케줄링이나 연산 융합은 수행하지 않는다.

- 준비한 배열과 원본 저장 공간의 주소, 크기, 자료형, 배치를 유지한다. 뷰가 남아 있는 동안 원본을 강제로 재할당하면 안 된다.
- 실행하는 동안 다른 스레드가 입력을 변경하거나 출력에 접근하지 않도록 동기화한다. 실행 중인 계획을 동시에 다시 실행하면 `BlockingIOError`가 발생한다. 서로 다른 계획이 같은 저장 공간을 참조할 때는 호출자가 순서를 보장한다.
- 검사에 실패하면 쓰기 전에 거절한다. 계산 중 오류가 발생하면 해당 호출의 결과를 폐기한다. 앞 단계에서 쓴 값은 되돌리지 않는다.

## NumPy 및 ctypes와 비교

```bash
python3 tools/benchmark_python.py --rows 256 --k 3 --cols 1 --batch 4
python3 tools/benchmark_python.py --rows 128 --k 128 --cols 128 --iterations 12 --provider auto --json
```

실행 계획 생성과 반복 시간을 분리한다. 단일 호출은 같은 행렬과 출력 배열로 NumPy, [ctypes](../include/axon/math.h), 직접 호출, 실행 계획을 비교한다. 일괄 호출은 서로 다른 행렬과 공통 오른쪽 입력을 사용한다. NumPy도 3차원 배치와 2차원으로 펼친 뷰를 모두 측정한다. 수치는 행렬곱 한 건당 시간이다. 크기와 반복 횟수에 맞는 경로를 선택한다. 특히 큰 행렬에서는 최적화된 BLAS 경로도 함께 비교한다.

## 실행 경로 선택

```python
import axon
import numpy as np

pool = axon.BufferPool(block_bytes=4096, slots=3)
a = pool.empty((256, 3))
b = pool.empty((3, 1))
a.fill(1)
b.fill(2)
runtime = axon.Runtime(profile="auto", pool=pool)
plan = runtime.prepare_matmul(a, b, expected_calls=10000)
print(runtime.profile_status, plan.method, plan.device, plan.provider, plan.kernel)
np.testing.assert_array_equal(plan.execute(), np.full((256, 1), 6, dtype=np.float32))
```

`Runtime`은 준비할 때 설정을 고른다. `execute()`는 같은 네이티브 객체를 호출한다. `out`을 지정하면 해당 배열을 쓰고, 생략하면 지정한 풀에서 출력 하나를 빌린다. 입력과 출력의 배치나 참조 수명에 관한 조건은 `axon.prepare_matmul`과 같다.

- `expected_calls`는 이 계획을 사용할 횟수다. 해당 CPU 런타임에서 처음 계획을 준비할 때는 `cold_calls`, 이미 준비한 적이 있다면 `warm_calls`를 사용한다. 측정 범위 안에서 기준에 도달하면 `prepared`, 도달하지 못했거나 기준을 찾지 못했으면 `direct`를 선택한다. `direct`도 배열을 보관하며 호출마다 내장 커널을 선택한다. `prepared`는 커널과 실행 자원을 미리 준비한다.
- 일치하는 규칙이 없거나 최대 측정 횟수를 넘으면 한 번만 쓸 때는 직접 실행하고, 반복할 때는 네이티브 계획을 만든다. 기본 CPU 경로는 내장 커널을 쓴다. 아래 두 조건에는 반복 횟수를 이용한 빠른 선택을 적용한다. 두 선택 모두 합성 입력으로 새 시험을 실행하지 않는다.
  - 20회 이상 반복하는 연속 128³ 내장 계획은 AVX2·FMA 환경에서 가능하면 AVX-512 8행, 그 외에는 6행 직접 타일을 사용한다. B가 바뀌어도 다음 실행에 반영한다.
  - 일반 `Runtime()`에서 두 2차원 배열의 M·N·K가 모두 256 이상이고 20회 이상 반복할 때 AVX2·FMA CPU는 설치된 AXON BLAS 모듈을 시도한다. AVX-512F가 있으면 oneMKL, 그 외에는 OpenBLAS를 먼저 시도하고, 둘 다 쓸 수 없으면 내장 경로로 돌아온다. CPU wheel은 내장 커널만 제공한다. `profile="off"`, 고정 풀, 실시간 모드, 별도 메모리·시간 제한에는 이 기본 BLAS 선택을 적용하지 않는다. 명시적으로 외부 비교를 요청한 경우에는 해당 정책을 따른다.
  - `json.loads(plan.diagnostics())`의 `reason="dense_blas"`는 위 규칙으로 BLAS를 선택한 경우다. `measured`는 비교 결과로 선택한 경우다. `calibration_peak_bytes`가 0이어도 공급자 자체의 내부 메모리와 초기화 비용이 있을 수 있다.
- `method="prepared"` 또는 `"direct"`, `provider="axon"`, `"auto"`, `"openblas"`, `"onemkl"`을 지정하면 CPU 프로파일보다 우선한다. 직접 실행에는 내장 AXON만 쓸 수 있다. 제공자나 커널이 측정 당시와 달라지면 검토한 준비 경로의 생성을 거부한다. `plan.diagnostics()`는 JSON 문자열이다. 로컬 라이브러리 경로가 포함될 수 있어 공개 파일에 그대로 붙이지 않는다.
- `device="cpu"`가 기본이다. CUDA 빌드에서 `device="cuda"`는 0번 장치에 실행을 요청한다. `device="auto"`는 준비 중 합성 배열로 CPU와 CUDA를 비교한다. 초기화, 첫 실행, 반복 실행, 호스트 전송 및 예상 호출 횟수를 반영한다. 독립적인 3차원 오른쪽 입력은 이 두 경로에서 지원하지 않는다. 장치가 없거나 보정 예산이 부족하면 오류를 반환한다. 실행 중에 장치를 바꾸지 않는다.
- `realtime=True`는 명시한 출력이나 고정 풀이 필요하다. CPU 내장 계획을 준비하고 Python 프로파일 읽기와 장치 비교를 생략한다. Python 스케줄링과 GIL 재획득 시간은 여전히 포함된다. 마감 검증에는 [네이티브 RT 도구](../tools/rt_scaling.py)를 사용한다.
- `runtime.hints`에는 해당 시험의 크기와 데이터 배치에서 관측한 풀·출력 재사용, 일괄 호출, 작업자 수 정보가 들어갈 수 있다. 애플리케이션의 스레드 수, CPU 배치, BLAS 설정은 자동 변경하지 않는다.

### 준비 비용과 재사용

`Runtime`은 기본적으로 CPU 실행 계획을 최대 32개까지 최근 사용 순서로 보관한다. `cache_size=0`으로 끌 수 있다. 캐시는 배열에 연결하기 전의 네이티브 계획만 보관한다. 입력의 크기·정밀도·정렬, 배치, 호출 횟수, 공급자, CPU 어피니티와 반올림 모드가 맞는지 확인한다. 외부 모듈 경로와 종속 파일도 확인한다. 새 배열에는 준비를 다시 요청한다. 기존 계획이 새 배열을 자동으로 참조하지 않는다.

`runtime.last_selection`은 가장 최근 준비의 선택 이유, 방법, 공급자, 커널, 장치, 메모리 캐시 상태와 준비 시간을 제공한다. `plan.cache_hit`은 메모리 캐시 재사용 여부다. `plan.diagnostics()`의 `cache`와 `kernel_cache`는 원래 네이티브 계획을 만들 때의 디스크 캐시 상태다. `runtime.clear_cache()`는 해당 Runtime의 CPU 캐시만 비우며 이미 받은 계획이나 디스크 파일을 없애지 않는다. 장비 제한이나 외부 메모리 정책이 바뀌면 Runtime을 다시 만든다.

```python
from pathlib import Path
import numpy as np
import axon

folder = Path.home() / ".cache" / "axon"
folder.mkdir(mode=0o700, parents=True, exist_ok=True)
a = np.ones((128, 128), dtype="f")
b = a.copy()
out = np.empty_like(a)
rt = axon.Runtime(profile="off", cache_directory=folder, calibrate=True,
                  tune_kernels=True, calibration_budget_bytes=4 * 1024**2)
plan = rt.prepare_matmul(a, b, out, expected_calls=10000)
print(rt.last_selection)
plan.execute()

# 이후 시작에서는 기존 기록을 읽고, 일치하지 않으면 기본 구현을 사용한다.
reader = axon.Runtime(cache_directory=folder, cache_only=True, tune_kernels=True)
again = reader.prepare_matmul(a, b, out, expected_calls=10000)
np.testing.assert_array_equal(again.execute(), a @ b)
```

- `cache_directory`는 실행 사용자가 소유하고 다른 사용자가 쓸 수 없는 기존 디렉터리다. 경로만 설정하면 자동 선택 시 기록을 읽는다. `cache_only=True`는 명시적 자동 공급자 선택에서도 새 보정을 막는다. 기록은 C++ 수치 캐시와 공유한다. 검토한 Python 프로파일과는 저장 형식과 용도가 다르다.
- `calibrate=True`는 일치하는 프로파일이 없는 반복 작업에서 공급자 비교를 허용한다. `tune_kernels=True`는 내장 커널 비교를 추가한다. 경로를 지정하지 않고 커널 비교를 요청해도 준비 중 보정이 발생할 수 있다. 호출 수가 20회 미만이면 새 수치 비교를 생략한다. 일치하는 프로파일보다 특정 공급자 비교를 우선하려면 `provider="auto"`를 명시한다.
- 캐시를 읽을 때 내장 구현과 각 공급자의 비교 기록을 따로 확인한다. 연산과 호출 기준 미달이거나 새 런타임에서 예상 절감 시간이 과거 파일 지문 검증 시간의 절반에도 못 미치면 해당 모듈을 열지 않는다. 한 번이라도 파일 지문을 보관한 런타임은 검증 비용 추정을 생략한다. 내장 경로를 유지하면 `cached_reference`, 검증 비용으로 제외한 후보에는 `verification_cost`가 표시된다. 외부 모듈을 실제 선택할 때는 파일 지문을 다시 확인한다. 소스나 빌드가 바뀌면 이전 측정 기록이 일치하지 않을 수 있다.
- `prepare_budget_us`의 기본값 0은 시간 제한 없음이다. 양수는 보정 중 선택 작업에 적용하는 협력적 한도다. 모듈 로딩을 강제로 중단하지 않는다. 새 프로세스에서 대형 BLAS 파일 지문을 검증하는 비용도 고려한다. RT 모드는 디스크 보정과 장치 선택을 허용하지 않는다.
- [종단간 측정](benchmark-python-total.ko.md)은 새 프로세스에서 첫 준비와 반복 준비, 실행 및 해제 시간을 나눠 기록한다. [CUDA 메모리와 그래프](python-device.ko.md)는 고정 호스트 메모리와 장치 상주 배열을 설명한다.

### 작업 공간과 입력 수명

```python
import numpy as np
import axon

a = np.ones((64, 64), dtype="f")
b = np.eye(64, dtype="f")
pool = axon.BufferPool(64 * 64 * 4, slots=3)
rt = axon.Runtime(realtime=True, pool=pool)
chain = rt.prepare_chain([a, b, b, b, b], expected_calls=1000)
assert chain.execute() is chain.out
np.testing.assert_array_equal(chain.out, a)
del chain

slots = rt.prepare_slots([(a, b), (a, b)], expected_calls=1000)
first = slots[0].execute()
second = slots[1].execute()
assert not np.shares_memory(first, second)
```

`prepare_chain`은 2차원 행렬을 왼쪽부터 차례로 곱한다. 외부에 노출하지 않는 중간 결과는 최대 두 블록을 번갈아 사용한다. `axon.graph`는 기존대로 각 계획의 출력을 남긴다. `prepare_slots`는 입력 쌍마다 별도 출력이 있는 계획을 준비한다. 소비자가 결과를 읽는 동안 호출자가 같은 슬롯을 다시 사용하지 않아야 한다. 풀 고갈 시 `BlockingIOError`를 반환한다.

SIMD 행렬곱을 사용할 수 있다면 `rt.prepare_matmul(a, b, pack_b="always")`로 매번 갱신되는 B를 열 블록별로 복사할 수 있다. `pack_b="snapshot"`은 준비 시점의 B 전체를 패킹한다. 이후 원래 B의 변화는 반영되지 않는다. 두 모드 모두 2차원 B와 내장 CPU 커널이 필요하고, 자동으로 스냅샷을 만들지 않는다. 풀을 지정하면 출력 외에 패킹용 블록 하나가 필요하다. RT에서 패킹하려면 고정 풀을 제공한다. `packed_bytes`로 필요한 바이트 수를 확인한다.

## 1차원 FFT

```python
import axon
import numpy as np

x = np.arange(1024, dtype=np.float32)
forward = axon.prepare_fft(x, op="rfft")
inverse = axon.prepare_fft(forward.out, op="irfft", n=x.size)
forward.execute()
np.testing.assert_allclose(inverse.execute(), x, atol=0.001)
```

길이는 2의 거듭제곱이어야 한다. `fft`와 `ifft`는 1차원 `complex64` 또는 `complex128`을 쓴다. `rfft`는 실수 N개를 같은 정밀도의 복소수 N/2+1개로 변환한다. 길이 1에서는 복소수 하나를 출력한다. `irfft`는 반대 방향으로 변환한다. `out`에 재사용할 배열을 넘길 수 있다. 제공자는 `axon`, `auto`, `onemkl`이다. `axon.graph`는 CPU의 `MatmulPlan`과 `FFTPlan`을 함께 받는다.

### 행렬곱에서 실수 FFT로 연결하기

아래 예제는 3채널 입력을 가중합한 직후 같은 풀 블록에서 FFT 입력을 읽는다. 가중합과 FFT 사이의 복사는 없다. 실행 중에는 입력·중간 결과·출력을 다른 스레드에서 수정하지 않는다.

```python
n = 1024
pool = axon.BufferPool(block_bytes=3 * n * 4, slots=4)
frame = pool.empty((n, 3), dtype=np.float32)
weights = np.array([1, -0.5, 0.25], dtype=np.float32)
work = pool.empty(n, dtype=np.float32)
spectrum = pool.empty(n // 2 + 1, dtype=np.complex64)
magnitude = pool.empty(n // 2 + 1, dtype=np.float32)
mix = axon.prepare_matmul(frame, weights, out=work)
fft = axon.prepare_fft(work, out=spectrum, op="rfft")
graph = axon.graph([mix, fft])

def peak(samples):
    np.copyto(frame, samples)
    np.abs(graph.execute(), out=magnitude)
    return int(np.argmax(magnitude))
```

[프레임 측정기](../tools/benchmark_signal.py)는 NumPy 2 이상의 출력 버퍼를 사용한다. 시드를 고정한 4개 신호를 순환하고 실행 순서를 라운드마다 뒤집는다. 입력 복사부터 피크 위치를 얻을 때까지 시간을 잰다. 각 경로의 첫 프레임과 준비 비용은 반복 분포와 분리한다. 첫 프레임을 재기 전에 참조 스펙트럼을 계산하므로 라이브러리 최초 로드 시간은 포함하지 않는다. 피크와 스펙트럼 오차 검증은 측정 구간 밖에서 실행한다. 센서 읽기나 통신 대기는 포함하지 않는다.

```bash
python3 -B tools/benchmark_signal.py --size 1024 --precision 32 --rounds 6 --samples 100 > frame.json
python3 -B tools/benchmark_signal.py --check frame.json
```

## Python 프로파일

[측정 도구](../tools/benchmark_features.py)와 [프로파일 도구](../tools/python_profile.py)는 같은 CPython 환경에서 실행한다. NumPy 외에 `threadpoolctl`이 있으면 로드된 BLAS와 실제 스레드 수를 기록한다. 실제 스레드 수를 확인할 수 없으면 측정은 가능하고 설정 생성은 거부한다. 결과 폴더와 정책 파일에는 새 경로를 지정한다.

```bash
target=board-a
run="build-python/measure-$(date -u +%Y%m%dT%H%M%SZ)"
export PYTHONPATH="$PWD/build-python${PYTHONPATH:+:$PYTHONPATH}"
python3 tools/benchmark_features.py build-python "$run" --suite python --no-counters
file=$(python3 tools/python_profile.py pack "$run" --target "$target")
python3 tools/python_profile.py check "$file"
python3 tools/profile_catalog.py --kind python --json
python3 tools/python_profile.py review "$file" --local --policy "$run/local.json"
python3 tools/python_profile.py verify "$file" --local --policy "$run/local.json"
python3 tools/replay_python_profile.py "$file" --local --policy "$run/local.json" > "$run/replay.json"
```

`--no-counters`를 사용하면 CPU 성능 이벤트를 열지 않고 `counters_requested=false`와 `status=disabled`를 기록한다. 권한 거부와 구분할 수 있다. 이 옵션은 Python 전용 수집과 개별 `benchmark_python.py`에 적용된다. GPU도 측정하려면 Python 전용 수집 명령에 `--cuda`를 추가한다.

`verify`는 원자료에서 정책을 다시 계산해 대조한다. `replay_python_profile.py`는 같은 장비와 CPU 허용 목록에서 실행한다. 규칙마다 새 Python 프로세스를 열어 처음과 초기화 후에 기록된 최대 호출 수를 `expected_calls`로 전달한다. 매 단계에서 입력을 세 번 바꿔 실행하고 출력 배열과 값을 확인한다. 측정 범위 밖의 호출 수와 사용자가 지정한 제공자도 확인한다. 재생 결과는 동작 검증용이다. [장치별 원자료와 재생 기록](../benchmarks/python-fleet-20261227/)에서 예를 볼 수 있다.

Linux AArch64에서 기본 하드웨어 키가 없고 ACPI로 부팅한 경우 Python은 DMI 제조사·제품, 허용 CPU별 MIDR, 명령어 기능, 물리 메모리와 커널 버전의 해시로 장치를 구분한다. 식별에 필요한 값이 없으면 정책 생성을 거부한다.

`pack`은 측정 파일과 매니페스트의 체크섬을 대조한다. 기본 저장 위치는 `benchmarks/python/<target>/<UTC>.json`이다. 별도 저장소는 `--root`로 지정한다. 원하는 크기로 실행한 `benchmark_python.py --json` 파일 하나도 입력할 수 있다. 전체 수집에는 다음 항목이 들어간다.

| 파일 | 측정 항목 |
|---|---|
| `python-f32.json`, `python-f64.json` | 단건과 묶음, NumPy, ctypes, AXON, 호출별 p50·p95·p99·최댓값, 준비·첫 실행·해제, 손익분기점, CPU 카운터 |
| `python-workloads.json` | 풀 대여·고갈·재사용, 복사와 뷰, 전처리, 공통·독립 입력, 그래프, 작업자 1·2·4개의 처리량과 CPU 사용률 |
| `python-fft.json` | FFT·IFFT·RFFT·IRFFT의 크기별 준비 시간, 연산당 중앙값, 수치 오차, NumPy 출력 재사용 여부 |
| `python-device.json` | `--cuda`를 추가한 경우의 CPU·자동·CUDA, 일반·고정 호스트 메모리, 장치 상주, 전송 바이트와 첫 결과 도착 시간 |

`--quick`은 동작 확인용이다. CUDA 수집은 `AXON_WITH_CUDA=ON`과 `AXON_WITH_RUNTIME_C=ON`으로 빌드한 후 `axon_python`과 `axon_runtime_c`를 함께 준비한다. 고정 메모리와 상주 측정은 같은 ctypes 일반 메모리 경로를 대조군으로 둔다. 상주 계산의 반복 시간에서 초기 업로드와 검증용 읽기는 제외한다.

`plan.counters(1000)`은 호출 스레드에서 계획을 1,000회 연속 실행해 사용자 영역 CPU 이벤트를 읽는다. 매 호출의 Python 비용, 다른 스레드 및 GPU 연산은 이 카운터의 범위 밖이다. `denied`나 `unsupported` 등에서 카운터 값은 비어 있다. `multiplexed`는 실제 계수 시간에 따라 환산한 값도 제공한다.

### 측정 기록에서 설정 만들기

단건 경량 계획과 준비한 계획을 각각 별도 프로세스에서 실행한다. 같은 호출 수에서 측정 순서를 교대하고 최초 사용과 재사용을 따로 평가한다. 각 비교는 배열을 묶는 시점부터 해제까지의 총시간을 사용한다. Python 시작과 모듈 가져오기 시간은 제외한다. 준비한 계획의 시간 비율 중앙값이 0.95 이하이고 쌍의 3분의 2 이상에서 이긴 호출 수를 찾는다. 이후 측정한 모든 큰 호출 수에서도 조건을 만족해야 한다.

- `--local` 설정은 같은 부팅에서 `axon.Runtime(profile="경로/local.json")`으로 명시해 사용한다. 부팅 식별자는 SHA-256 값으로 기록한다.
- 공유 설정은 서로 다른 부팅에서 같은 조건으로 수집한 기록이 세 개 이상 필요하다. 각 기록에 호출 수별 5쌍 이상, 처리량 5라운드 이상, 호출 지연 표본 100개 이상이 있어야 한다. 한 부팅이라도 기준을 찾지 못하면 해당 기준은 비워 둔다. 기준이 모두 있으면 가장 큰 값을 사용한다.
- CPU 키, 커널, CPU 허용 목록, AXON 빌드, 확장 모듈 체크섬, Python ABI, NumPy, BLAS 설정을 대조한다. 행렬 크기, 정밀도, 행 간격과 64바이트 경계에서의 주소 오프셋도 일치해야 한다. 현재 행렬 규칙은 양쪽이 2차원인 입력에 적용한다. CPU 배치나 BLAS 구성이 바뀌면 런타임을 다시 만든다.
- 공유할 설정은 검토 후 `profiles/python/<target>.json`에 둔다. `AXON_PYTHON_PROFILE`로 이 파일을 지정하거나 확장 모듈 옆에 `axon-python-policy.json`으로 설치한다. 원본 기록은 자동 적용되지 않는다. `profile="off"`로 설정 읽기를 끈다. 지문은 파일 간 일관성 확인용이다. 출처를 신뢰할 수 있는 설정만 사용한다.

```bash
mkdir -p profiles/python
policy="profiles/python/$target.json"
python3 tools/python_profile.py review benchmarks/python/"$target"/*.json --policy "$policy"
python3 tools/python_profile.py verify benchmarks/python/"$target"/*.json --policy "$policy"
export AXON_PYTHON_PROFILE="$PWD/$policy"
```

`python3 tools/profile_catalog.py --json`은 기존 장치·RT·Python 파일의 고유 검증기를 거쳐 하드웨어, 런타임, 수치 연산, Python, RT, 원본 정보를 함께 표시한다. 과거 보드 기록, 가상 머신의 호스트 배치 검증 여부와 누락 횟수는 원래 기록을 따른다.

[온도 센서 실습](sensor.ko.md)에서는 장치 입력, 재사용하는 FFT 계획, 원격 응답을 연결하고 각 구간의 시간을 따로 기록한다.
