# FabricPlanner 분할 계획과 독립 측정

[`FabricPlanner::choose`](../include/axon/fabric_planner.hpp)는 같은 불변 데이터와
출력 행을 처리할 수 있는 CPU·GPU 대안 중 한 가지를 고른다. 네트워크 연결,
메모리 할당과 실제 제출은 호출자가 담당한다. 유효한 단일 로컬 대안이 없으면
선택을 중단한다. 원격 실행을 검증하지 못한 경우 `selected`는 로컬 기준이다.

## 후보와 비용

- 각 `Profile`은 측정한 작업자, 장치, 버전, 링크와 현재 식별값을 가진다.
  호출자는 연산·정밀도·모델·드라이버·설정이 바뀌면 버전을 바꾸고, 경로나
  링크 조건이 달라지면 링크 식별값을 갱신한다. 미승인·준비 실패·미래 시각,
  TTL 만료 또는 식별값 불일치는 `exclusions`에 기록한다. 같은 시계 기준의
  나노초를 사용한다. 제출 직전에 현재 상태로 다시 평가한다.
- 최대 16개 프로파일에서 1·2·4개 작업자의 조합을 검사한다. 동일한 작업자
  번호를 가진 스레드 수·커널·장치 대안은 한 조합에 한 번만 포함한다.
  `baseline`은 유효한 단일 로컬 대안 중 최소 비용, `candidate`는 원격 작업자가
  하나 이상 포함된 최소 비용 계획이다. 각 부분의 출력은 서로 겹치지 않으며
  요청한 구간을 빠짐없이 덮는다.
- 상주 가중치는 초기 전송 바이트를 0으로 둔다. 준비 비용은 각 작업자의
  초기화와 초기 전송 비용의 합이다. 원격 초기 전송에는 왕복 한 번을 더한다.
  매 호출에서 작업자별 큐 대기, 왕복, 행당 계산 시간 × 행 수, 전송 시간의 합을
  구한다. 작업자 중 가장 긴 값과 다중 작업자의 최종 병합 시간을 더한다.
  전송 시간은 바이트를 초당 바이트로 나눈 뒤 ns로 환산한다. 장치와 네트워크의
  비용을 하나의 프로파일로 합칠 경우 측정값에 포함된 항목을 중복 계산하지 않는다.
- 행 분할은 p50, p99, 두 값의 80:20 가중치를 각각 사용하여 예상 완료 시각을
  맞추고 정수 잔여 행을 배분한다. 최종 순위는 호출 비용에 준비 비용을 예상 반복
  횟수로 나누어 더한 뒤 p50 80%, p99 20%를 적용한다. 각 구간의 백분위수를
  조합한 값은 추정치다. 이 절차는 모든 정수 분할의 최적성을 보장하지 않는다.
- `break_even_calls`는 p50 호출 비용이 절약될 때 추가 준비 비용을 회수하는
  최소 반복 수다. 절약이 없거나 표현 범위를 넘으면 `null`이다.

## 선택과 실패 처리

실제 선택에는 같은 작업·입력·출력과 대조군으로 별도 측정한 `Holdout`이 필요하다.
최초 측정 계획 두 개를 보존하고 결과가 일치할 때만 `matched_and_correct`를
설정한다. 계획이나 프로파일이 바뀌면 이전 결과로 원격 실행을 승인하지 않는다.
원격 후보의 p99가 로컬 이하여야 하며, 처리량 1.6배 이상 또는 p50 지연 20% 이상
감소 중 하나를 충족해야 한다. `reason`은 승인 또는 로컬 복귀 사유를 나타낸다.

`fallback`은 제출된 조각이 0개이며 `delivery::not_sent`가 확인된 일시적 거절만
처리한다. 실패한 작업자를 제외한 로컬 대안을 다시 평가한다. 일부라도 시작했거나
전달이 불확실하면 재전송하지 않는다. 요청 저널에서 상태를 확인해야 한다.

`classify`는 언어 모델의 토큰 의존 경계 한 곳을 검토하는 보조 함수다.
LAN에서 왕복·대기·전송의 p99 합이 절약할 계산 시간보다 작아야 파이프라인
후보가 된다. WAN은 독립 시퀀스만 검토한다. 이 분류는 실제 모델 실행 결과나
가속 승인에 해당하지 않는다.

## 오프라인 CLI

`axon_fabric_planner_test --plan`은 표준 입력에서 아래 형식을 읽고 JSON을 출력한다.
각 프로파일의 순서가 0부터 시작하는 `index`다. 기호 50과 99는 ns 단위 p50과 p99다.

```text
rows repeats max_workers merge50 merge99 profile_count [dataset version now_ns]
kind trusted ready threads setup50 setup99 compute50_per_row compute99_per_row queue50 queue99 rtt50 rtt99 bw50_Bps bw_slow_Bps stage_bytes_per_row call_bytes_per_row fixed_bytes_per_call [worker]
holdout local_tps fabric_tps local50 fabric50 local99 fabric99 [matched_and_correct]
```

- `kind`는 `local_cpu`, `local_gpu`, `remote_cpu`, `remote_gpu`다.
  플래그는 0 또는 1이다. 원격 RTT는 양수이며 전송이 있으면 두 대역폭 모두
  양수다. `bw_slow_Bps`는 지연 p99에 대응하는 느린 대역폭이다.
- 작업자 기본 번호는 로컬 1, 원격 2다. 시간과 식별값을 명시하려면 작업자 번호 뒤에
  `measured_at_ns ttl_ns measured_device measured_version measured_link current_device current_version current_link`
  를 붙인다. 생략 시 단일 측정 시점 1, TTL 1로 처리한다.
- 마지막 `holdout` 행은 선택 사항이다. 이 행을 넣는 것은 현재 프로파일에서
  나온 두 계획을 별도 측정하고 정답을 확인했다는 호출자의 선언이다.
  결과가 일치하지 않으면 끝에 0을 넣는다. CLI는 원본 측정 파일의 출처를 확인하지 않는다.

합성 입력으로 배치만 시험하는 예시다.

```bash
build/axon_fabric_planner_test --plan <<'INPUT'
65536 100 2 2000 3000 2
local_cpu 1 1 4 100 100 30 40 50 60 0 0 0 0 0 0 0
remote_gpu 1 1 0 1000 1200 5 8 200 300 50000 75000 1e9 8e8 0 4 64
INPUT
```
