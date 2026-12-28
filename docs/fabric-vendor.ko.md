# Fabric 선택 전송 어댑터

[공개 C++ API](../include/axon/fabric_vendor.hpp) · [구현](../src/fabric_vendor.cpp) · [Python NIXL 어댑터](../python/axon_fabric_vendor.py) · [빌드 옵션](../cmake/FabricVendor.cmake)

세 경로 모두 명시적으로 선택한다. C++의 `Admission{enabled, trusted_peer, verified_route}`와
Python의 같은 이름의 인자는 기본값이 모두 거짓이다. 호출자가 상대를 인증하고, 해당 장치·링크·전송 방향과
버퍼 종류를 검증했을 때만 세 값을 참으로 설정한다. 인자 자체는 인증·경로 검증을 수행하지 않는다.
프로파일러나 기본 실행 정책에 자동으로 경로를 추가하지 않는다.

| 경로 | 호출자가 준비할 항목 | 완료 기준 |
|---|---|---|
| UCX UCP | 같은 컨텍스트의 워커, 송신 엔드포인트, 등록할 DRAM 또는 CUDA 메모리 | 정확한 태그와 길이로 수신 완료 또는 송신 버퍼의 로컬 사용 완료 |
| NCCL | 초기화가 완료된 통신 그룹의 로컬 랭크별 통신자, 명시적 CUDA 스트림과 GPU 버퍼 | 그룹 제출 완료 후 모든 로컬 스트림의 이벤트 완료와 통신자 오류 확인 |
| NIXL UCX | 고유한 두 에이전트 이름, 연속 DRAM 또는 CUDA 텐서, 인증된 별도 제어 채널 | 전송 완료 후 핸들 해제와 대상 메타데이터 제거. 내보낸 쪽은 일치하는 영수증까지 확인 |

C++ `capabilities()`는 연결된 UCX·NCCL 라이브러리의 버전을 조회한다.
Python `nixl_discoverable()`은 패키지 탐색 결과만 반환한다. 라이브러리 유무로
RDMA, GPUDirect, P2P, VRAM 전송 또는 노드 간 통신 성공을 판정하지 않는다.

## 빌드와 시험

SDK 없이 CPU에서 사용할 때 두 전송 옵션은 기본값 OFF로 둔다.
명시적으로 켠 SDK의 헤더나 라이브러리가 없으면 CMake가 경고하고 해당 어댑터는 사용 불가 상태로 남는다.

```bash
cmake -S . -B build-fabric -DAXON_WITH_BULK=OFF -DAXON_WITH_FABRIC=ON -DBUILD_TESTING=ON
cmake --build build-fabric --target axon_fabric_vendor_test
ctest --test-dir build-fabric -R '^fabric_vendor' --output-on-failure
```

C++ 기본 시험은 접근 거부와 버퍼 유효성, 비활성 SDK 처리를 확인한다.
Python 3.10 이상이 있으면 SDK 대역을 쓰는 CPU 시험도 실행한다. 이 시험은 NIXL을
가져오지 않는다. 별도 SDK 경로를 사용할 때는 다음 옵션 중 필요한 것만 추가한다.

- `-DAXON_FABRIC_WITH_UCX=ON`은 UCX 1.13 이상 개발 헤더와 libucp, libucs를 요구한다.
  별도 설치 위치에는 `-DAXON_UCX_ROOT=...`를 준다.
- `-DAXON_FABRIC_WITH_NCCL=ON`은 NCCL 헤더·라이브러리, CUDA 런타임·CRT·CCCL 헤더와
  libcudart를 요구한다. `AXON_NCCL_ROOT`, `AXON_CUDART_ROOT`, `AXON_CUDA_HEADERS`로
  경로를 지정할 수 있다. C++ 호스트 API를 사용한다.

다음 명령은 실제 SDK와 장치를 사용하는 선택 시험이다. GPU 두 대를 독점할 수 있는 환경에서
가시 장치를 지정한다. 시험 프로세스는 UCX를 자체·공유 메모리 전송으로 제한하고 NCCL의
네트워크 인터페이스는 로컬 루프백으로 제한한다. NIXL 시험은 설치된 `nixl._api`와
UCX 플러그인으로 한 프로세스의 두 로컬 에이전트 간 64바이트 DRAM 읽기·쓰기를 확인한다.

```bash
timeout 15s build-fabric/axon_fabric_vendor_test --ucx
CUDA_VISIBLE_DEVICES=0,1 timeout 45s build-fabric/axon_fabric_vendor_test --nccl
timeout 30s python3 -B tests/fabric_vendor_test.py --nixl
```

## C++ 수명과 오류 처리

`Buffer::data`는 실제 버퍼 시작 주소를 가리키는 소유권 있는 `shared_ptr<void>`다.
별칭 생성자를 사용해 상위 할당의 수명을 유지할 수 있다. 연속된 유효 바이트 범위, CUDA 장치
번호와 소유 객체가 일치해야 한다. 별도 `owner`가 워커·통신자·스트림 등 관련 SDK 객체를
계속 보유해야 한다. 버퍼 재할당·동시 읽기와 쓰기·장치 재설정은 완료 전까지 금지한다.
객체별 호출은 한 소유자가 직렬화한다.

[UCX의 UCP 계층](https://openucx.readthedocs.io/en/master/faq.html)을 사용해
`UcxRegion`이 `ucp_mem_map`으로 등록하고, 메모리 종류를 조회해 선언과 비교한다.
`post(Direction::receive, tag)`와 `post(Direction::send, tag)`는 영역 전체를 한 번에
주고받는다. 수신은 워커 단위이므로 인증된 상대마다 충돌하지 않는 태그가 필요하다.
`poll()`이 워커를 진행하고, 성공하면 같은 등록을 다시 쓸 수 있다. 미완료 요청이 있으면
다음 제출과 `close()`를 거절한다. 송신 완료와 상대 애플리케이션의 소비 확인은 구별한다.
자체 시험은 같은 워커에 수신을 먼저 걸고 4 KiB를 3회 전송해 전체 내용을 확인한다.

[NCCL 송수신](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html)은
`NcclBatch::Operation::exchange`에서 같은 상대에 대한 `ncclSend`와 `ncclRecv`를
[한 그룹에 제출](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)한다.
`sum_f32`와 `sum_f64`는 [ncclAllReduce](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html)의
합을 사용한다. 같은 통신 그룹의 랭크마다 입력·출력은 겹치지 않아야 하며, 크기는 같아야 한다.
모든 참여자가 일치하는 연산을 같은 순서로 호출해야 한다. 블로킹 통신자와 캡처 중이 아닌
명시적 스트림만 사용한다. 여러 GPU를 한 스레드로 구동하면 로컬 랭크 전부를 한 배치에 넣는다.
그룹 제출 자체가 대기할 수 있다. 시험의 외부 시간 제한은 이 구간도 포함한다.

미완료 객체를 버리거나 제출 이후 완료 여부를 확인할 수 없으면 관련 할당과 핸들을
프로세스 종료까지 격리한다. 불확실한 작업을 재전송하지 않는다. 장애가 발생한 통신 그룹과
결과의 사용을 중단하고, 작업자가 외부에서 별도 복구를 수행한다.

## NIXL의 한 번만 쓰는 등록

[NIXL 공식 절차](https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md)와
[Python SDK](https://github.com/ai-dynamo/nixl/blob/main/src/api/python/_api.py)를 사용한다.
각 에이전트는 쓰기 가능한 연속 버퍼 하나 또는 PyTorch CPU·CUDA 연속 텐서 하나를
`DRAM` 또는 `VRAM`으로 등록한다. CUDA 생산 스트림의 완료는 호출자가 먼저 확인한다.

1. 각 측이 `NixlUcx(name, buffer, enabled=True, trusted_peer=True, verified_route=True)`를 만든다.
   실행마다 새 이름을 사용하고 동일한 소유 스레드에서 호출한다.
2. 대상이 `offer(initiator_name, "READ")` 또는 `"WRITE"`로 한 영역의 메타데이터와
   일회성 식별자를 내보낸다. 방향은 시작 측 기준이다. 제어 채널은 호출자가 제공한다.
   메타데이터와 주소는 비밀로 취급하고 로그에 남기지 않는다.
3. 시작 측은 상대 신원·세션·권한을 확인한 뒤 `post(exporter_name, operation, offer)`를
   한 번 호출한다. `poll()`은 진행 중이면 `None`을 반환한다. 핸들 해제를 거절하면 기존
   핸들로 완료를 재확인한다. 완료 후 영수증을 제어 채널로 전달하고 `close()`한다.
4. 대상은 같은 세션에서 받은 영수증으로 `confirm(receipt)`한 뒤 `close()`한다.
   영수증의 식별자는 인증을 대체하지 않는다. 전송이나 해제가 불확실하면 등록을 유지한다.

## 두 GPU의 양방향 전송 비교

```bash
for session in 1 2 3; do
  CUDA_VISIBLE_DEVICES=0,1 timeout 90s build-fabric/axon_fabric_vendor_test --nccl-bench "$session" \
    > "exchange-${session}.jsonl"
done
```

[측정 코드](../tests/fabric_vendor_bench.inc)는 방향당 4 KiB·256 KiB·4 MiB를 양쪽에서
동시에 교환한다. 각 크기마다 4쌍을 예열하고 48쌍을 측정한다. 각 방식이 24번씩 먼저
실행되도록 순서를 섞는다. 세션 번호가 입력과 순서를 결정한다.
`pinned`는 두 장치의 다운로드를 제출하고, 반대 장치의 다운로드 완료 이벤트에 의존하는
업로드를 각각 제출한다. `nccl`은 위의 그룹 송수신 API를 사용한다.

- `elapsed_ns`는 제출부터 두 GPU의 완료 확인까지다. 매회 입력 갱신과 출력 초기화, 완료 후
  양방향 전수 검산은 제외한다. NCCL 어댑터의 호출별 이벤트 관리 비용은 포함한다.
- `init_ns`는 프로세스별 초기 조회 비용이다. 크기별 `setup_ns`는 GPU 버퍼와 스트림의
  `common_setup_ns` 및 해당 방식의 통신자 또는 고정 메모리와 이벤트 준비 비용을 포함한다.
  같은 준비 시간이 매 행에 반복된다.
- `bytes`는 방향당 크기, `payload_bytes`와 `verified_bytes`는 양방향 합계다.
  `h2d_bytes`와 `d2h_bytes`는 측정 구간의 명시적 복사량이다. NCCL 내부 전송 경로는
  계측하지 않는다. 두 장치의 상호 접근 가능 여부도 실제 사용 경로를 입증하지 않는다.
