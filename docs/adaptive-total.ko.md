# 준비부터 결과 소비까지 측정한 실행 경로 선택

`assess_total`은 이미 측정한 두 경로를 비교한다. 실행 시 기본값은 `off`다.
측정, 프로파일 저장, 준비 시 적용을 분리한다. 실시간 모드에서는 승격하지 않는다.
CPU와 GPU의 병렬 실행 구간을 더하면 총시간이 왜곡될 수 있으므로 단일 시계의 경과 시간을 사용한다.

## 측정 계약

- 동일 형상·dtype·stride·메모리 소유권·출력 검증·스레드·장치·버전·상주 상태·예산·N을 묶어
  `key`를 만든다. `workload_key`의 그래프와 환경 해시에 세부 조건을 포함한다.
  기준 경로는 같은 계약에서 검증된 가장 빠른 단순 경로로 고정한다.
- `fresh`는 새 프로세스, `new_shape`는 같은 Runtime에서 새 계획 준비,
  `reuse`는 이미 준비한 동일 계획을 다시 실행하는 조건이다. 조건별로 각각 기록한다.
- 한 세션에서 기준과 대안을 한 쌍으로 측정한다. 경로별 독립 프로세스와 순서 균형,
  학습 자료와 검증 자료의 독립성은 측정자가 확인한다. 양쪽에 같은 양의 정수 세션 ID를 쓰고
  다음 쌍에서 재사용하지 않는다. ID 검사만으로 프로세스 독립성을 보증할 수 없다.
- `total_ns`는 앱 측정 시작부터 N번째 출력 소비까지의 실제 경과 시간이다.
  `fresh`에서는 Runtime, 장치 조회, 정책 로드, 계획 준비, 업로드와 첫 실행을 포함한다.
  외부에서 잰 프로세스 기동·종료 비용은 별도로 보고한다.
  `setup_ns`는 첫 호출 직전까지, `first_ns`는 첫 호출 시간을 뜻한다.
  `Candidate.n`과 `calls`는 첫 호출을 포함한 N이다. p50·p99·기한 초과는 모든 호출에서 구한다.
  `warm_p50_ns`는 2번째부터 N번째 호출의 중앙값이며 모르면 0을 쓴다.
- 두 경로의 출력 일치, 소유권·동기화·alias 계약, 실제 사용 가능 여부를
  `correct`, `ordered`, `available`로 확인한다. 직접 잰 총시간이 없으면 `direct=False`로 기록한다.
  입력값, 주소, 키 원문에 해당하는 장치 식별자를 프로파일에 저장하지 않는다.

## 판정과 적용

`train`은 제안을 고정한 1~16쌍, `holdout`은 별도의 6~32쌍이다.
검증 호출이 총 100회 미만이면 `insufficient_tail`로 거절한다.
따라서 N=1은 진단 전용이다. 이 최소 표본으로 p99의 정밀도를 보증하지 않는다.

모든 쌍에서 기존의 준비 비용·p50·p99·시간 제한·메모리 판정을 통과하고,
대안의 직접 총시간이 더 짧아야 한다. 검증 쌍별 `대안 총시간 / 기준 총시간`의 중앙값이
0.9 이하여야 한다. 두 중앙 비율의 평균은 정수 정밀도로 비교한다.
독립된 연속분포 표본 6쌍에서는 최솟값과 최댓값이 모집단 중앙값을 포함할 확률이
96.875%다. 승격 조건상 구간 상한도 1 미만이다.
Python의 `duplex`는 검증된 단일 슬롯 `pinned`와 비교하며 매 쌍에서 10% 이상 단축해야 한다.
메모리 한도는 실제 준비 단계에서도 확인한다.

| 주요 거절 이유 | 의미 |
|---|---|
| `identity`, `session`, `route_drift` | 키·시작 조건·세션 쌍·경로 불일치 또는 세션 재사용 |
| `indirect`, `invalid_timing` | 간접 합계 또는 일관되지 않은 호출 기록 |
| `same_route`, `ineligible` | 동일 경로 또는 기능·안전·메모리 조건 미충족 |
| `total`, `insufficient_gain` | 한 쌍 이상 총시간 비개선 또는 검증 중앙값 기준 미달 |
| `p99`, `deadline`, `proposal` | 지연 악화, 기한 초과 또는 기존 보수적 선택 기준 미달 |

```python
import axon_adaptive as policy

# collect()는 앱에서 소비까지 직접 측정한 TotalRun 두 개를 반환한다.
train = [collect(session=1)]
holdout = [collect(session=i) for i in range(2, 8)]
options = dict(state="fresh", calls=512, pinned_bytes=0, device_bytes=0)
decision = policy.assess_total(train, holdout, key=key, mode="tune", **options)
if decision.accepted:
    policy.publish_total(root, key, train, holdout, mode="tune", **options)

# 다음 준비 시 현재 허용된 경로만 사용한다.
route = policy.resolve_total(root, key, "cpu", allowed=("cpu", "cpu1"),
                             mode="apply", **options)
```

`root`는 본인 소유인 비공개 디렉터리다. 기존 원자 저장을 사용하고
`axon.adaptive.total.1`의 키와 시작 조건별로 별도 파일을 사용한다.
저장 가능 크기는 한 세대 7,936바이트, 두 세대를 담는 파일은 16KiB다.
초과 시 저장을 거부한다. TTL은 기본 1시간, 최대 7일이다.
파일 손상, 만료, 예산 불일치, 미지원 경로에서는 기존 경로를 유지한다.
`rollback_total(root, key, "fresh", mode="apply")`는 이전 세대를 복원하거나 유일한 세대를 비활성화한다.
C++ RowPlan의 판정 함수는 [adaptive_select.hpp](../include/axon/adaptive_select.hpp)의
`axon::hetero::assess_total(train, holdout, key, state, tuning)`이다.
C++ 경로별 버퍼 크기·배치 검사와 Python 전용 배치 파이프라인의 검사는 각 API에서 맡는다.

## 손익분기 추정과 과거 자료 재생

시작비 S는 준비와 첫 호출의 합, W는 이후 호출의 중앙값이다.
`break_even_calls`는 `S + (N - 1) × W`에서 대안이 처음으로 엄격히 저렴해지는 정수 N을 구한다.
반복당 절감이 없거나 측정값이 없으면 추정하지 않는다.
학습 세션별 추정의 최댓값을 다음 실험의 참고값으로 쓴다. 경계 전후의 실제 N으로 다시 잰다.
기존 `setup + N × p99`는 비교 점수로만 쓴다.

```sh
cmake --build build --target axon_adaptive_replay axon_adaptive_total_replay
python3 -B benchmarks/adaptive-20261228/verify.py --selector build/axon_adaptive_replay
PYTHONPATH=python python3 -B tests/adaptive_total_test.py \
  --binary build/axon_adaptive_total_replay \
  --replay benchmarks/adaptive-20261228 > crossings.csv
```

마지막 명령은 판정 회귀와 C++ 대조 후 과거 4장치 × 3조건 × 6세션의 추정치를 CSV로 출력한다.
원자료의 [A4000 mixed](../benchmarks/adaptive-20261228/fresh.csv)는 DMA와 GDR 경로를 비교했다.
6쌍 모두 GDR의 반복 중앙값이 낮았지만 준비와 513회 호출의 간접 합계는 5쌍에서 더 컸다.
세션 순서별 손익분기 추정값은 2,616·2,843·6,688·1,724·2,870·1회다.
실제 앱의 정책 조회와 결과 소비를 포함한 직접 총시간이 없어 전부 진단용으로 남긴다.
이 자료에서 새로운 GPU 경로를 활성화하지 않는다.
