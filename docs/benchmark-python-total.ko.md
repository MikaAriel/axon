# Python 행렬곱의 준비부터 해제까지 측정하기

[Python 확장 모듈을 빌드](python.ko.md#빌드와-설치)하고 같은 가상 환경에서 [측정 도구](../tools/benchmark_python_total.py)를 실행한다. `PYTHONPATH`에는 빌드 디렉터리나 설치한 라이브러리 디렉터리를 지정한다. 선택 패키지 `threadpoolctl`이 있으면 실제로 로드된 BLAS의 버전과 스레드 수도 기록한다.

```bash
python3 tools/benchmark_python_total.py --quick
python3 tools/benchmark_python_total.py --rows 256 --k 3 --cols 1 \
    --counts 1 4 16 64 256 --rounds 6 --json > total.json
python3 tools/benchmark_python_total.py --check total.json
```

기본 입력은 FP32 행렬 `(256, 3)`과 열 행렬 `(3, 1)`이다. `--vector`는 오른쪽 입력을 `(3,)`으로, `--precision 64`는 양쪽 자료형을 FP64로 바꾼다. `--batch 4`는 네 행렬이 오른쪽 입력 하나를 공유하도록 한다. `--cpu N`은 프로세스가 사용할 수 있는 논리 CPU 중 하나에 시험을 고정한다.

| 경로 | 호출 방식 |
|---|---|
| `numpy` | `np.matmul(a, b, out=out)` |
| `numpy_flat` | 배치가 2 이상일 때 입력과 출력을 2차원 행렬곱에 맞는 뷰로 펼쳐 NumPy 호출 |
| `direct` | `axon.matmul(a, b, out=out)` |
| `bound` | `axon.prepare_matmul(..., method="direct")`로 배열을 묶고 `execute()` 호출 |
| `prepared` | `method="prepared", provider="axon"`으로 준비한 계획 실행 |
| `auto` | 기본 `axon.Runtime()`이 실제 호출 횟수와 프로파일에 따라 선택한 계획 실행 |
| `calibrated` | `--calibrate`로 추가한 `axon.Runtime(calibrate=True)`의 계획 실행 |
| `tuned` | `--tune-kernels`로 추가한 `axon.Runtime(calibrate=True, tune_kernels=True)`의 계획 실행 |
| `pack_always` | `--packing`으로 추가한 `pack_b="always"` 계획에서 호출마다 B를 패널 단위로 재배치 |
| `pack_snapshot` | `--packing`으로 추가한 `pack_b="snapshot"` 계획에서 준비 시 B 전체를 재배치해 보관 |
| `openblas`, `onemkl` | `--providers`로 지정한 제공자의 계획 실행 |

```bash
python3 tools/benchmark_python_total.py --batch 4 --vector --precision 64 --quick
python3 tools/benchmark_python_total.py --rows 128 --k 128 --cols 128 \
    --counts 1 24 128 --calibrate --tune-kernels --providers openblas onemkl --rounds 4
python3 tools/benchmark_python_total.py --rows 128 --k 128 --cols 127 \
    --counts 1 8 64 --packing --rounds 4 --json > packing.json
python3 tools/benchmark_python_total.py --check packing.json
```

[외부 수치 모듈](numeric-kernels.ko.md)이 필요하면 설치한 제공자만 지정한다. 요청한 모듈을 사용할 수 없거나 다른 제공자가 응답하면 시험에 실패한다. `--calibrate`는 보정을 허용하며 실제 선택 사유는 `selection.reason`으로 확인한다. 호출 횟수가 적거나 일치하는 프로파일이 있으면 보정을 건너뛸 수 있다.

`--tune-kernels`는 내장 커널까지 비교하는 경로를 추가한다. `--calibrate`도 함께 지정하면 제공자만 비교할 때의 준비 비용을 나란히 확인할 수 있다. `tuned` 경로에서 보정한 경우 `selection.avx512_candidates`에 AVX-512 후보 등록 여부가, `selection.kernel_trials`에 후보별 선택·제외 사유가 남는다. 기존 측정 파일에서는 생략된 옵션을 꺼진 상태로 해석한다.

## 오른쪽 행렬 재배치 비용

`--packing`에는 열이 둘 이상인 공통 2차원 B가 필요하다. CPU와 자료형, 행렬 크기를 지원하는 SIMD 커널이 없으면 해당 시험은 실패한다. 옵션을 생략하면 두 경로를 실행하지 않는다.

두 경로 모두 기본 시험에서는 묶음마다 계획과 작업 공간을 새로 만든다. `pack_snapshot`의 최초 복사는 `setup_ns`에, `pack_always`의 반복 복사는 실행 시간에 포함된다. 시험은 B 값을 유지한다. 실제로 B를 수정하는 작업이라면 스냅샷은 다시 준비해야 최신 값이 반영된다.

`summary`에서 `vs_prepared`는 동일 라운드의 기본 AXON 준비 경로 대비 총시간 비율이다. 각 묶음의 `selection`에서 `pack_b`, 패널 너비와 깊이(`panel_width`, `panel_depth`), 확보한 작업 공간(`workspace_bytes`)과 재배치 데이터가 동시에 차지하는 크기(`packed_bytes`)를 확인한다. 이 두 경로는 계획 캐시를 쓰지 않아 `cache`가 `disabled`다.

## 측정 범위와 결과

한 라운드에서 같은 호출 횟수와 입력을 모든 경로에 적용한다. 각 경로와 호출 횟수마다 새 Python 프로세스에서 연속으로 두 묶음을 실행한다. 예를 들어 `--counts 24`는 첫 묶음에서 24번, 재사용 묶음에서 24번 호출한다. `--batch 4`라면 묶음당 행렬곱은 96건이다.

- `first`는 최초 준비와 호출을 포함한다. `Runtime`을 쓰면 생성 비용 `runtime_create_ns`도 첫 묶음의 `setup_ns`에 들어간다.
- 기본 시험의 `reused`는 같은 프로세스와 배열, 같은 `Runtime`에서 다시 준비한다. 각 묶음 끝에 기존 계획을 해제하므로 두 번째 묶음에서 계획을 새로 연결하는 시간도 잰다. `selection.cache`의 `miss`, `hit`, `disabled`로 캐시 사용 여부를 구분한다. `selection.prepare_ns`는 런타임 내부의 준비 시간이며 `setup_ns`에 포함된다.
- `--same-plan`을 지정하면 처음 만든 계획과 뷰를 두 묶음 모두 사용한 뒤 한 번만 해제한다. 예를 들어 `--counts 10`의 `expected_calls`는 20이다. 이때 첫 묶음의 해제와 둘째 묶음의 준비 비용은 0이고 런타임 경로의 두 번째 `selection.cache`는 `held`다. 같은 계획을 쓴 경우와 새 계획이 캐시에 적중한 경우를 따로 집계한다.
- `total_ns`는 `setup_ns`, 첫 실행 `first_call_ns`, 후속 실행 합계 `remaining_ns`, 계획 또는 뷰 해제 `teardown_ns`를 더한 값이다. `lifecycle_ns`는 두 묶음의 합에 최종 `runtime_destroy_ns`를 더한다.
- 표의 수치는 묶음당 나노초 중앙값이다. `/np`는 라운드마다 같은 호출 횟수의 NumPy 총시간으로 나눈 비율의 중앙값이다. 1보다 작으면 해당 경로가 빠르다. JSON의 `summary`에서 `vs_direct`와 배치용 `vs_numpy_flat`도 확인할 수 있다. 항목별 중앙값을 합하면 총시간 중앙값과 다를 수 있다.

`lifecycle_ns`는 프로세스 시작, 모듈 가져오기, 64바이트 정렬 입력과 출력 할당, 출력 초기화, 진단 수집과 결과 검사를 제외한다. `lifecycle_vs_numpy`는 같은 라운드의 이 총시간을 NumPy 총시간으로 나눈 비율의 중앙값이다. 첫 실행부터 외부 공급자를 검증하는 정책에서는 `provider_verify_ns`가 이미 준비 시간에 들어 있다. 벤치마크 보고서용 지문 조회 비용 `provider_inspection_ns`는 별도다.

`startup_ns`는 부모가 프로세스 시작을 요청할 때부터 자식이 NumPy·AXON을 가져올 때까지다. `first_result_ns`는 같은 시작점부터 첫 계산이 반환될 때까지의 벽시계 시간이다. 측정기 자체의 환경 조사, 입력 및 참조값 생성도 포함하므로 실제 서비스의 시작 시간은 서비스 경로에서 따로 측정한다. 두 값 모두 `lifecycle_ns`와 구간이 중첩될 수 있어 더하지 않는다.

각 묶음의 최종 출력을 작은 정수 입력으로 구한 FP64 참조값과 정확히 비교한다. OS 파일 캐시와 물리 CPU 캐시는 초기화하지 않는다. 캐시 재사용 전후에는 런타임 초기화와 첫 호출 비용도 달라지므로 두 묶음의 차이 전체를 계획 캐시 효과로 해석할 수 없다.

`--seed`로 입력과 경로 순서를 재현한다. 홀수 라운드에서 경로 순서를 섞고 다음 라운드는 각 호출 횟수에서 순서를 뒤집는다. BLAS 스레드 수는 1로 요청하며 관측값이 다르면 결과를 거부한다. `conditions.blas_inspected`가 거짓이면 실제 스레드 수는 미확인 상태다. `--quick`은 한 라운드만 실행하는 기능 점검용이다. `--check`는 파일의 지문, 측정 순서와 개수, 시간 합계 및 요약을 다시 검사한다. 이 결과를 런타임 선택 정책으로 자동 등록하지 않는다.

[하드웨어별 원자료와 재현 명령](../benchmarks/python-total/README.md)에서 동일 조건으로 실행한 NumPy와 AXON의 총시간을 비교할 수 있다.

## 측정 비용으로 탐색 여부 판단하기

기본 `Runtime()`은 호출 횟수만 보고 새 보정을 시작하지 않는다. 준비할 때 `tuning_costs`를 지정하면 보정으로 줄일 수 있는 시간과 추가 비용을 먼저 비교한다. 힌트를 생략하면 기존의 `calibrate`, `tune_kernels`, `device` 옵션대로 동작한다. CPU에서 프로파일이 일치하면 해당 정책이 우선한다. `provider="auto"`를 명시하면 이 사전 비용 판단과 CPU의 20회 문턱을 건너뛰고 비교를 요청한다. 기존 캐시와 보정 예산은 유지된다. RT 고정 계획에서는 새 탐색을 허용하지 않는다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 tools/benchmark_python_total.py --rows 128 --k 128 --cols 128 \
    --counts 19 20 21 1000 --rounds 4 --calibrate --tune-kernels --json > total.json
python3 tools/benchmark_python_total.py --tuning-costs total.json \
    --counts 1000 --tune-kernels > costs.json
```

```python
import json
from pathlib import Path
import axon
import numpy as np

costs = json.loads(Path("costs.json").read_text())
pool = axon.BufferPool(128 * 128 * 4, slots=3)
a, b, out = (pool.empty((128, 128)) for _ in range(3))
a.fill(1)
b.fill(2)
runtime = axon.Runtime(profile="off", tune_kernels=True)
plan = runtime.prepare_matmul(a, b, out, expected_calls=1000, tuning_costs=costs)
print(runtime.last_selection)
for _ in range(1000):
    plan.execute()
np.testing.assert_array_equal(out, np.full_like(out, 256))
```

내보내기는 원본 검증을 통과한 실제 보정과 기본 실행의 짝을 사용한다. 부팅 식별자가 있고 `--quick` 없이 같은 호출 수를 3라운드 이상 측정해야 한다. `--tune-kernels`를 빼면 `calibrated` 경로를 사용하므로 런타임의 `tune_kernels`도 끈다. `--same-plan` 측정 자료라면 내보낼 때 묶음당 횟수를 지정하고, 준비할 때는 두 묶음의 합계를 지정한다.

같은 계획에서 첫 실행을 제외한 평균을 건당 비용으로 본다. 실행 수명 비용에서 이 평균과 호출 수의 곱을 빼면 초기화·탐색·첫 호출의 추가 비용·해제가 남는다. 기본 시험에서는 첫 묶음과 최종 런타임 해제를, 계획을 유지한 시험에서는 두 묶음 전체를 쓴다. 같은 라운드에서 구한 보정 경로의 추가 고정비를 최소 0으로 제한한 뒤 중앙값을 저장한다. 별도 검증 시드와 부팅이 필요한 로컬 추정치다. 공유 장치 정책으로 등록하지 않는다.

내보낸 비용은 부팅, 빌드, Python 정책 지문, 배열 형상·정밀도·정렬, 호출 횟수와 커널 탐색 설정에 묶인다. 실제 출력 배열을 전달해야 한다. 탐색을 허용하기 전에는 BLAS 등 전체 환경도 확인하고 검증 비용을 반영한다. `cost_unmatched`는 조건 불일치, `cost_unknown`은 자료 부족, `cost_unprofitable`은 이익 없음, `cost_budget`은 예상 고정비가 준비 예산을 넘는 경우다. 모두 새 비교를 생략한다.

직접 비용을 측정한 경우 `tuning_costs=dict(baseline_ns=800, candidate_ns=300, fixed_ns=10000)`처럼 전달할 수 있다. `fixed_ns`에 탐색, 외부 라이브러리 첫 로드, 추가 초기화·해제 차이를 한 번만 포함한다. 건당 후보 비용에 넣지 않은 반복 복사와 재배치는 `transfer_ns`와 `repack_ns`로 전달한다. 장치 자동 비교에는 `transfer_ns`가 필수이며 이미 포함했다면 0으로 명시한다. 수동 추정치는 호출자가 현재 입력과 일치하는지 확인한다. `{}`는 비용이 미상임을 뜻한다.

`estimated_net_ns`는 예상 호출 수에 건당 절약 시간을 곱하고 추가 고정비를 뺀 값이다. 양수가 되어야 탐색한다. `break_even_calls`는 이 값이 처음 양수가 되는 최소 정수 호출 수다. 건당 이익이 없으면 `None`이다. 이 계산으로 실제 이득을 보장할 수 없으므로 별도 실행에서 총시간을 다시 확인한다.
