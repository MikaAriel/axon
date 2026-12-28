# CPU 행렬 체인의 행 분할

입력과 출력은 전체 배열로 전달하고, 중간 행렬만 일정한 행 수로 제한하는 실험 기능이다. 한 프레임을 한 번 호출하며 타일 순회는 C++에서 수행한다. 기존 [간편식](python-boundary.ko.md)에 `tile_rows`를 추가해 명시적으로 선택한다. 장치 자동 선택, GPU 전송 타일, [직접 프레임 작성](cpu-frames.ko.md)의 분할 여부와는 독립적이다.

```python
import axon
import numpy as np

rng = np.random.default_rng(37)
x = rng.integers(-3, 4, (94240, 7)).astype("f")
w = rng.integers(-3, 4, (7, 32)).astype("f")
v = rng.integers(-3, 4, (32, 7)).astype("f")
out = np.empty_like(x)
rt = axon.Runtime(device="cpu", profile="off", memory_limit="32MiB")
plan = rt.prepare(lambda x, w, v: (x @ w) @ v, x, w, v,
                  constants=(1, 2), expected_calls=32, tile_rows=4096)

assert plan(x, out=out) is out
np.testing.assert_array_equal(out, (x @ w) @ v)
print(plan.selection["intermediate_bytes"], rt.memory_stats()["peak_bytes"])
```

## 실행과 메모리

- [준비 단계](../python/_axon_runtime.py)에서 첫 행렬곱과 두 번째 행렬곱의 계획을 각각 한 번 만든다. 나머지 행이 있으면 마지막 타일의 끝을 전체 행 끝에 맞춘다. 앞 타일과 겹친 행은 다시 계산한다. 한 행짜리 나머지에서만 별도 스칼라 커널로 바뀌는 것을 막고 같은 중간 버퍼와 계획을 재사용한다. 전체 행을 초과한 요청은 전체 행 수로 제한한다.
- [네이티브 실행](../src/python_expression.inc)은 입력과 출력을 검증한 뒤 GIL을 한 번 해제한다. 각 타일에서 `X[offset:end] @ W`를 계산하고 그 결과에 V를 곱해 같은 행의 출력에 쓴다. 결합 순서와 dtype을 유지한다. 행 크기에 따라 커널이나 공급자가 달라질 수 있어 일반 부동소수점 입력에 대해 비트 단위 동일성을 보장하지 않는다.
- `selection["tile_rows"]`는 실제 분할 행 수, `tail_rows`는 나머지 행 수다. `binding`은 일반 크기 타일의 마지막 연산 선택을 나타낸다. `intermediate_bytes`는 정렬 비용을 제외한 중간 행렬 한 개의 크기이며 전체 실행 방식에서도 두 단계 식이면 확인할 수 있다.
- 1,148,550행과 중간 폭 32에서 FP32 전체 중간 행렬은 147,014,400바이트(약 140.2MiB), 4,096행 타일은 524,288바이트(512KiB)다. 일반 체인의 최대 두 개 임시 버퍼 재사용은 살아 있는 행렬 개수를 제한하고, 여기서는 두 단계 체인의 유일한 임시 행렬의 행 수를 줄인다.
- 전체 입력을 보존할 수 있는 슬롯과 재사용 출력, 상수 스냅샷 및 선택형 패킹 버퍼도 필요하다. `rt.memory_stats()["peak_bytes"]`는 런타임에서 관리하는 메모리의 누적 최대치다. 외부 입력, NumPy와 공급자 할당 등을 포함할 수 있는 프로세스 최대 RSS는 별도로 측정한다.

## 적용 범위와 실패 처리

`tile_rows`에는 최소 4행을 지정한다. 두 연산 중 하나라도 출력이 한 열이면 최소 8행이다. 입력 행 수가 이보다 작으면 전체 행 수를 지정할 수 있다. 명시적 CPU에서 좌결합 행렬곱 두 번을 지원하며 첫 번째 피연산자는 가변 입력이고 식에 한 번만 등장해야 한다. 가중치를 매번 바꾸려면 `constants`를 생략하고 `plan(x, w, v, out=out)`으로 호출한다. 상수로 지정한 배열은 준비할 때 스냅샷을 만든다. 실시간 정책과 기한 설정에서는 기존 고정 계획을 사용한다.

부분 중첩도 감지하며 출력과 겹치는 가변 입력은 첫 번째 타일을 쓰기 전에 전체를 복사한다. 이 바이트 수는 성공한 호출 후 `plan.transfer_stats["last_snapshot_bytes"]`에서 확인한다. 모양이나 dtype, 읽기 전용 출력 등 검증 오류는 출력 쓰기 전에 반환한다. 실행 중 공급자 오류가 발생하면 호출이 실패하며 이미 쓴 행을 포함해 출력 전체를 버려야 한다. 동시 실행에는 별도 계획과 출력이 필요하다. [회귀 시험](../tests/python_tile_test.py)에서 중첩, 상수 스냅샷, 수명, 예산, 동시 호출과 나머지 행을 검사한다.

자동 분할은 꺼져 있다. 실제 반복 횟수에서 준비를 포함한 총시간, 꼬리 지연, 메모리 사용량을 함께 비교해야 한다. 예제의 4,096행은 측정할 후보 중 하나다.
