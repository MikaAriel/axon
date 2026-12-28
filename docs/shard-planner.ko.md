# 독립된 행을 두 CPU 작업자에 분배하는 실험

[선택기](../include/axon/shard_planner.hpp)는 출력 행끼리 의존하지 않는 계산에 사용한다.
[실험 도구](../tools/benchmark_shard_peer.py)는 256×256 행렬과 길이 256 벡터의 곱을
128행씩 나눈다. 각 프로세스에서 실제 `axon::bulk::LocalPeer::ask`가 작업을
스레드에 넘기고 그 안에서 `axon::math::gemv<float>`를 호출한다.
프로세스 사이에는 호출자가 지정한 표준 입출력 파이프를 사용한다.
gRPC `Peer`·`Server`, RDMA, GPU 간 통신과 통합 VRAM은 시험 범위에 없다.
포트를 열거나 서비스를 시작하지 않는다.

## 실행

소스 루트에서 다음처럼 의존 라이브러리가 필요 없는 단일 실행 파일을 만들 수 있다.
C++23 컴파일러와 Python 3.10 이상을 사용한다.

```bash
mkdir -p build-shard
g++ -std=c++23 -O2 -pthread -DAXON_HAS_LOCAL=1 -Iinclude \
  src/shard_planner.cpp src/frame.cpp src/pool.cpp src/local.cpp src/math.cpp src/matmul.cpp \
  tests/shard_planner_test.cpp -o build-shard/worker
build-shard/worker
python3 -B tools/benchmark_shard_peer.py --trusted --require-peer \
  --local build-shard/worker --peer build-shard/worker --repeats 5
```

위 명령은 한 호스트의 두 프로세스를 검증한다. 서로 다른 두 노드로 시험하려면
각 노드용 실행 파일을 준비하고 이미 인증된 SSH 경로만 사용한다.
`--local`과 `--peer`는 사용자가 직접 확인한 명령이어야 한다.
도구가 각 명령에 `--worker`를 덧붙인다. 아래 변수는 기존 SSH 별칭과
원격 실행 파일을 가리킨다. 개인 경로와 접속 정보를 결과에 넣지 않는다.

```bash
python3 -B tools/benchmark_shard_peer.py --trusted --require-peer \
  --local build-shard/worker \
  --peer "ssh -T -oBatchMode=yes -oStrictHostKeyChecking=yes ${PEER_ALIAS} ${PEER_WORKER}" \
  --repeats 5
```

`--trusted`는 호출자의 명시적 동의다. 도구는 상대의 신원이나 두 호스트의
물리적 분리를 독립적으로 확인하지 않는다. `--require-peer`는 두 번째 작업자를
사용하지 못한 경우 로컬 계산 결과를 기록하고 실패 코드로 종료한다.

## 배치와 장애 처리

- 같은 데이터셋·버전·행 범위·입출력 크기를 확인한 경우에만 상주 데이터로 인정한다.
  작업자는 행 범위별 입력을 한 번만 등록하고, 다른 버전과 이미 사용한 요청 번호를 거절한다.
  버전을 바꾸려면 새 세션을 시작한다.
- `choose`는 신뢰·준비 상태와 확인한 CPU 능력을 적용한 뒤 행 수 × 행당 계산 시간,
  왕복 지연, 전송 바이트 ÷ 대역폭을 합산한다. 업로드가 필요하면 한 번 더 왕복한다.
  동률이면 앞 후보를 택한다. `verified`의 NCCL·NIXL·GPUDirect 값은 확인하지 않아
  모두 `false`다.
- 실험은 각 작업자에 한 조각씩 미리 올리는 `resident_only` 배치를 실행한다.
  `may_stage_worker`는 다른 곳에 입력을 복사할 수 있을 때의 개별 조각별 예상 선택이다.
  두 작업자가 동시에 쓰는 자원, 큐 대기와 전송 방향별 차이는 추정에 반영하지 않는다.
- `--peer false`로 사전 실패를 재현할 수 있다. 원격 준비나 입력 등록이 실패하면
  계산 요청을 보내기 전에 `fallback`이 로컬 작업자에 두 번째 조각을 배치한다.
  계산 요청 이후 응답이 끊기거나 불완전하면 `run_unconfirmed_no_retry`로 종료한다.
  로컬에 다시 제출하지 않는다.

## JSON 해석

`status=verified`이면 매 회차 256개 결과가 Python 정수 기준값과 모두 일치했다.
입력은 재현 가능한 합성 바이트이며 벡터 원소는 1~13이다. 모든 중간 합이
2²⁴보다 작아 FP32에서 정확한 정수로 표현된다. 두 작업자를 검증할 때는
`fallback=null`과 `plan`의 작업자 번호 0·1도 확인한다.

| 필드 | 측정 범위 |
|---|---|
| `profiles` | 기동, 왕복 5회, 32 KiB 전송·확인 3회, 별도 합성 입력으로 GEMV 3회. 유효 업로드 대역폭은 전송 크기를 확인 응답까지 걸린 시간의 중앙값으로 나눈 값이다. |
| `setup_ns` | 프로세스 시작부터 보정·입력 배치·계획 수립 완료까지 |
| `samples[].wall_ns` | 한 회차의 요청 전송부터 두 조각 수신·결합까지. 정답 대조는 제외한다. |
| `samples[].shards[]` | 조각별 요청·응답 시간, 작업자 내부 LocalPeer 준비·대기·연산 시간, 해당 작업자의 누적 디스패치 수 |
| `setup_and_runs_ns` | 준비와 전체 회차 및 결과 대조. 입력 생성, Python 기준값 계산과 프로세스 종료 시간은 제외한다. |

이 실험은 분할 실행과 결과 검증을 다룬다. 단일 노드 대비 가속 여부는 같은 입력과
같은 실행 조건의 대조 실험이 있어야 판단할 수 있다.
