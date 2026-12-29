# Python 반복 연산 실행 계획

동일한 형상의 행렬이 매번 새 주소로 들어오면 아래처럼 함수를 한 번 준비한다. 주소까지 고정된다면 기존 `rt.prepare_matmul(a, b, out).execute()` 또는 `rt.prepare_chain`을 쓴다. 한 번만 호출할 때는 `axon.matmul(a, b, out=out)`도 이미 입력을 복사하지 않는 네이티브 함수다.

```python
import axon
import numpy as np

rt = axon.Runtime(device="cpu")
x = np.ones((256, 3), dtype=np.float32)
w = np.ones((3, 1), dtype=x.dtype)
out = np.empty((256, 1), dtype=x.dtype)
plan = rt.prepare(lambda x, w: x @ w, x, w, expected_calls=1000)
for frame in (x, 2*x):
    assert plan(frame, w, out=out) is out
    np.testing.assert_array_equal(out, frame @ w)
print(plan.selection["direct_cpu"], plan.transfer_stats)
```

고정 가중치는 `plan = rt.prepare_product(x, w)`로 준비해 두고 `plan(frame, out=out)`으로 호출한다. `rt.prepare_product(x, w, v)`는 `(frame @ w) @ v`를 계산한다. 가중치는 준비할 때 복사하므로 값을 바꾸려면 계획을 새로 만든다.

함수에서 고정할 인수는 `rt.prepare(lambda frame, weights: frame @ weights, x, w, constants="weights")`처럼 매개변수 이름으로 지정한다. 여러 개라면 `constants=("w", "v")`처럼 나열한다. 기존의 0부터 시작하는 인덱스도 쓸 수 있다. 이름과 인덱스로 같은 인수를 중복 지정하거나 모든 인수를 고정하면 오류가 발생한다. 실행할 때는 남은 인수만 함수 선언 순서로 전달한다. 오른쪽 결합, 일반 Python 제어 흐름, 자동 미분은 지원하지 않는다.

## API 계약과 내부 실행

- 입력은 형상과 dtype이 준비 시점과 같은 네이티브 FP32 또는 FP64의 2차원 정렬된 C 연속 NumPy 배열이다. 읽기 전용 입력은 허용하며 출력은 쓰기가 가능해야 한다. 비연속 배열을 암묵적으로 복제하지 않는다.
- [Python 준비](../python/_axon_runtime.py)는 동일 Runtime의 정책과 버퍼 풀로 그래프를 구성한다. `prepare`는 함수의 코드 객체별 피연산자 순서만 약한 참조를 사용한 LRU에 넣는다. `prepare_product`는 순서가 정해져 있어 이 단계를 건너뛴다. 캐시 크기는 `cache_size`이며 0이면 끈다. `clear_cache()`로 비운다. `selection["descriptor_cache"]`에서 결과를 확인한다. 사용자 배열, 상수 값과 장치·공급자 결정은 이 캐시에 넣지 않는다.
- [C++ 진입점](../src/python_expression.inc)은 CPython vectorcall로 인수와 `out`을 받아 실제 주소, 형상, dtype, 정렬·연속성, 내부 버퍼 중첩 및 쓰기 권한을 매번 확인한다. 호출별 포인터를 기존 계획의 지역 복사본에 결합한다. 중간 배열은 그래프가 계속 보유하며 수치 연산은 [기존 Step 및 Product](../src/python.cpp)를 호출한다. 실행 중 GIL을 놓고 모든 단계가 끝나면 다시 획득한다.
- 출력이 입력과 전부 또는 일부 겹치면 해당 가변 인수만 기존 준비 버퍼에 복사한다. 같은 인수를 식에서 여러 번 쓸 때는 한 번만 복사한다. `plan.transfer_stats["last_snapshot_bytes"]`는 마지막 성공 호출의 중첩 보존 바이트다. 상수 초기화, 공급자 내부 복사와 하드웨어 트래픽은 포함하지 않는다. 일반 호출도 중첩에 대비한 준비 버퍼는 유지하므로 상주 메모리가 사라지는 것은 아니다.
- 계획은 호출자가 준 가변 배열을 다음 호출까지 붙잡지 않는다. 호출 도중 배열을 수정하거나 메모리를 해제·재할당하지 않는다. `resize(refcheck=False)`와 외부 버퍼 강제 해제도 금지한다. 동시 실행에는 별도 계획과 출력이 필요하다. 기본 출력은 재사용되므로 이전 값을 보관하려면 다른 `out`을 전달한다. 예산 초과는 준비 단계에서 실패할 수 있다.
- [직접 프레임 생산](cpu-frames.ko.md)은 생산자가 쓸 최종 위치를 선택할 수 있을 때만 명시적으로 사용한다. 한 프로세스 안에서는 기존 배열을 그대로 전달하는 편이 단순하다.

## 공급자와 장치 결정

표준 CPU 휠은 내장 커널을 사용한다. OpenBLAS 또는 oneMKL을 연결한 별도 빌드에서는 자동 CPU 정책의 FP32 좁은 출력이 내장 `baseline`으로 결정된 경우에 한해 별도 후보를 검사한다. 대상은 M ≥ 32,768, K 8~64, N 2~7, 예상 8회 이상, 총 2²¹행 이상이다. 표본을 만들기 전 작은 작업과 짧은 반복을 제외하는 보수적 시작값이다. 이 범위의 모든 형상이 검증된 것은 아니다.

기존 자동 공급자 선택기를 4,096행의 합성 입력에 적용한다. 준비한 계획의 결과를 확인한 뒤 5회 중앙값으로 비교한다. 후보가 두 배 넘게 빠르고 온전한 4,096행 묶음에서 예상되는 절감액이 탐색·준비 비용의 두 배 이상일 때만 교체한다. 양쪽 모두 CPU에 상주하므로 이 비교의 추가 장치 전송은 0바이트다. `sample_setup_ns`, `sample_rows`, `break_even_calls`는 비교 가능한 후보가 있을 때의 추정 근거다. 실제 전체 배열에서 같은 비율이 유지된다는 보장은 없다.

명시적 공급자·실행 방식, 프로파일 비활성화, 고정 풀·명시적 메모리 제한, 별도 보정 예산, 캐시 전용, 기한·실시간 등 기존 제약을 우선한다. CPU와 GPU의 자동 선택은 [기존 비용 비교](automatic-runtime.ko.md)를 사용한다. CUDA 컨텍스트와 호스트 전송을 포함한 CPU 대비 이익을 확인하지 못한 상태에서 GPU를 새 기본값으로 지정하지 않는다. [전송 규칙](host-transfer.ko.md)의 독립 부팅 및 검토 조건을 유지한다.

## 단계별 구현 및 수용 기준

| 단계 | 코드와 검증 | 수용 기준 |
| --- | --- | --- |
| P0 기준 재현 | `tools/reproduce_python_calls.py`, `benchmark_cpu_boundary.py`, `diagnose_python_dispatch.{py,cpp}` | e465dfd 설치본과 원래 호출 재현, 4경로, 두 정밀도와 출력 소유권 구분, 개별 결과 대조 |
| P1 호출 경계 | `src/python_expression.inc`, `src/python.cpp`, `python/_axon_runtime.py`, `python/_axon_policy.py` | 소형 간편 호출의 p50·p99가 NumPy 이하, 고정 계획 회귀 점검, 중첩·오류·수명·동시성 회귀 통과 |
| P1 전체 처리시간 | `python/axon_frames.py`, `tools/benchmark_cpu_frames.py`, `tools/benchmark_cpu_provider.py` | 동일 산술과 출력, 단계별 시간·메모리 공개, 큰 입력에서 10% 이상 개선이 확인되지 않은 방식은 기본 적용 보류 |
| P0 병합 심사 | `tests/python_{boundary,descriptor,frames}_test.py`, `tests/wheel_smoke.py`, CTest, ASan·UBSan | CPU 설치본과 수명 시험 통과. 가속기 실장비는 별도 검증하며 p99·p99.9·최댓값과 기한 누락을 함께 판정 |

다음 검토는 실제 장시간 부하의 고정 경로 꼬리 지연, 생산자와 소비자 간 메모리 피크, CPU 공급자 표본의 대표성이다. 기한 보장이나 실서비스 성능 판단에는 실제 장치와 실제 입력의 별도 자료가 필요하다.

[구현별 측정 원자료와 한계](../benchmarks/python-boundary-20261228/README.ko.md)에서 반복 호출과 준비 포함 시간을 따로 확인할 수 있다.
