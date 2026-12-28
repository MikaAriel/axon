# AXON Fabric 실험 경로

고정된 입력을 반복 처리할 때 가중치와 중간 결과를 작업자에 보존하고, 새로운
입력과 결과만 교환하는 선택형 소스 빌드다. 앱의 기본 Runtime, SDK와 Python
wheel은 이 경로를 켜지 않는다. [실측 원자료와 한계](../benchmarks/fabric-20261228/README.md)를
확인한 뒤 장치와 전송 경로 단위로 승인한다.

## 빌드

Linux, C++23, CMake와 Python 3.10 이상에서 CPU 경로부터 검사할 수 있다.

```bash
cmake -S . -B build-fabric -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_FABRIC=ON -DAXON_WITH_LOCAL=ON -DAXON_WITH_BULK=OFF
cmake --build build-fabric -j2
ctest --test-dir build-fabric -R '^fabric_' --output-on-failure
python3 -B tools/check_fabric_delta.py --trusted --worker 'build-fabric/axon_fabric_worker --cpu'
```

CMake 소스 프로젝트에서 `axon::fabric`을 링크한다. gRPC는 `AXON_WITH_BULK=ON`과
기존 Bulk 의존성이 필요하다. GPU 작업자는 기존 CUDA 빌드에 Fabric 옵션을 더한다.
UCX와 NCCL은 [별도 옵션](fabric-vendor.ko.md)이며 기본값은 OFF다.
NIXL 어댑터는 소스 트리의 Python 모듈이다. SDK나 CUDA 지원이 없는 빌드에서
해당 장치 요청을 성공으로 취급하지 않는다.

## 호출 흐름

1. [fabric_profiler.py](../tools/fabric_profiler.py)가 승인된 명령의 표준 입출력으로
   크기별 응답 시간, 유효 대역폭, 애플리케이션 대기와 양 끝의 관측 정보를 남긴다.
   원격의 시작·종료 시점 경로 표시는 직접 연결, DERP, 피어 릴레이, 미확인으로 나뉜다.
   장치와 경로를 재검증하고 `valid(profile, time.time_ns(), path, revision)`을 호출한다.
   기본 TTL은 600초이며 호출자가 같은 장비라도 드라이버·가중치·요청 형식이나
   연결 조건이 바뀌면 revision을 올린다. 저장 파일은 인증 수단이 아니다.
2. [ResidentStore](fabric-resident.ko.md)가 불변 가중치와 변경 가능한 버퍼를
   구분한다. 두 제출 슬롯의 등록 예산과 CPU·장치·고정·물리 메모리 예산을 확인한다.
   변경 요청에는 객체 번호·세대·버전·체크섬과 바이트 범위를 함께 넣는다.
   호스트가 쓴 구간은 다음 장치 읽기 때 반영한다. 업로드 워커와 제출자의 작업이
   겹칠 수 있다. 동시에 두 DMA 엔진이 동작하는지는 측정하지 않았다.
3. [FabricPlanner](fabric-planner.ko.md)는 같은 작업자 안의 CPU·GPU 대안을
   구별하고 최대 4개 작업자의 1·2·4분할 비용을 비교한다. 별도 검증에서 동일한
   계획, 출력과 목표 성능이 확인된 경우에만 원격 후보를 선택한다. 앱은 제출 직전에
   현재 버전과 장치·경로·용량을 다시 확인한다.
4. [FabricTransport](fabric-transport.ko.md)는 기존 Peer/Server에서 승인된
   mTLS 또는 비공개 UDS를 사용한다. 작은 제어 작업과 최대 4KiB 결과를 지원한다.
   [벤치마크 작업자](../tests/fabric_worker.cpp)의 큰 행렬 전송은 별도의 인증된
   표준 입출력을 사용한다. 요청 ID와 임대 번호로 결과를 조회한 뒤 ACK한다.
   제출된 조각이 있거나 전달 여부가 불명확하면 재시도하지 않는다. 저널은 메모리에
   있으므로 작업자 재시작을 넘는 정확히 한 번 실행은 보장하지 않는다.
5. [LLM 실행기](fabric-llama.ko.md)는 승인된 두 작업자에 독립된 전체 요청을 분배한다.
   LAN 계층 분할은 비용 분류까지만 구현했다. KV 원격 이동과 실제 모델 파이프라인은
   활성화하지 않는다.

이 구성 요소의 조합과 인증·자원 승인 책임은 호출자에게 있다. `--trusted`는 명시적
실행 동의다. 전달한 명령과 피어의 안전성이나 GPU 여유를 자동 확인하지 않는다.
[GPUDirect RDMA 요구 조건](https://docs.nvidia.com/cuda/gpudirect-rdma/)은 별도로 확인한다.
드라이버 모듈의 존재나 기존 호스트 rsockets 풀로 GPU 직접 전송을 판정하지 않는다.
성능 프로파일과 등록 상태가 불명확하면 기존 단일 장치 경로를 유지한다.

## 원복

작업 제출을 중지하고 승인된 요청과 버퍼의 완료를 확인한다. 보류 중인 요청을
다른 피어로 재제출하지 않는다. 실행기를 종료한 후 별도 빌드에서
`-DAXON_WITH_FABRIC=OFF`를 지정하면 된다. 전역 설정이나 서비스 변경은 없다.
