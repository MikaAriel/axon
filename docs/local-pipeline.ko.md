# AXON 로컬 작업자와 수치 파이프라인

## Linux 보드에서 시작하기

한 프로세스 안에서만 프레임을 주고받으면 `axon::local`과 `axon::runtime`을 링크한다. 다음은 AXON 소스 디렉터리에서 실행하는 C++23 최소 구성이다.

```sh
cmake -S . -B build/local -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON \
  -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF -DAXON_WITH_TBB=OFF
cmake --build build/local --target axon_local_test axon_pipeline_test -j2
ctest --test-dir build/local -R '^(local_peer|pipeline)$' --output-on-failure
ldd build/local/axon_pipeline_test
```

`LocalPeer`는 gRPC, protobuf, YAML 없이 스레드 큐와 요청 풀을 사용한다. 설정은 C++ `Config`로 전달한다. `AXON_WITH_BULK=ON`이면 기존 `Peer`에서도 같은 파이프라인을 쓸 수 있다. `AXON_WITH_LOCAL`과 아래의 `AXON_WITH_SHM_SLOTS`는 각각 기본값이 꺼져 있다.

## GEMV 결과를 출력 프레임에 직접 쓰기

한 번 계산할 때는 `axon::math::matmul`, 반복할 때는 `Runtime::prepare_gemv` 또는 `prepare_matmul`을 쓴다. 아래 예제는 하나의 계획을 직접 실행하고 로컬 작업자로도 보낸다. 준비 시 입력과 출력의 주소는 저장하지 않는다. 행 간격은 원소 단위다. `numeric_only`는 정수 연산 보정과 oneTBB 초기화를 생략한다. 정수 호출은 계속 직렬로 처리할 수 있다.

```cpp
#include <axon/net/local.hpp>
#include <axon/runtime.hpp>
#include <axon/task/pipeline.hpp>

#include <array>
#include <chrono>
#include <cstring>

int main() {
    auto budget = std::make_shared<axon::memory::MemoryBudget>(1024 * 1024);
    axon::RuntimeOptions options;
    options.workload = axon::Workload::thread;
    options.pool_policy = axon::PoolPolicy::required;
    options.numeric_only = true;
    options.simultaneous = 2;
    options.frame_bytes = 2 * sizeof(float);
    options.memory_budget = 128;  // 64B blocks x 2
    options.managed_budget = budget;
    axon::Runtime runtime(options);
    runtime.initialize();

    const std::array<float, 6> a{1, 2, 3, 4, 5, 6};
    const std::array<float, 3> x{1, 2, 3};
    std::array<float, 2> y{};
    axon::math::MatrixView<float> A{a, 2, 3};
    auto plan = runtime.prepare_gemv(A, x, y);
    if (plan.execute(A, x, y) != AXON_OK || y[0] != 14 || y[1] != 32) return 1;

    axon::task::NumericPipeline pipeline(plan, options.simultaneous);
    auto cfg = runtime.thread_config("sensor");
    axon::bulk::LocalPeer peer(cfg, [](axon::context, axon::bulk::Bytes bytes) {
        std::array<float, 2> values;
        if (bytes.size() != sizeof(values)) return 0;
        std::memcpy(values.data(), bytes.data(), sizeof(values));
        return int(values[0] == 14 && values[1] == 32);
    });
    auto ctx = axon::context::for_timeout(std::chrono::seconds(1));
    auto result = pipeline.execute(peer, ctx, A, x);
    return result && result->reply == 1 ? 0 : 1;
}
```

- `execute`는 입력을 동기적으로 읽어 계산한 뒤 소유권이 있는 프레임을 큐에 넘기고 수신 확인까지 기다린다. 기본 동시 호출 수는 계획의 `slots`를 따른다. 위처럼 두 번째 인수로 별도 한도를 지정할 수 있다. 계획 복사본은 외부 FFT 디스크립터를 공유한다. 파이프라인은 디스크립터가 없을 때 즉시 `busy / not_sent`를 돌려준다. 초과 시 `busy`를 반환한다. 같은 작업자 안에서 자신의 응답을 기다리는 호출도 거부한다.
- `MatrixView` 호출은 같은 읽기 전용 입력을 두 번 사용할 수 있고 마지막 행 뒤의 패딩을 허용한다. 출력과 입력은 분리한다. `plan.requirements()`에서 입력별 최소 길이와 출력 바이트를 조회한다.
- 기존 `execute<T>`에 두 span을 넘기는 호출에서는 입력 크기를 실수 스칼라 개수로 정확히 맞춘다. 행렬은 마지막 행 뒤의 패딩을 제외한 범위이며, 두 입력이 겹치면 거부한다. 복소 FFT는 길이 `n`에 대해 입력과 출력 각각 `2*n`개를 사용하고 두 번째 입력은 생략한다. 실수 FFT의 출력은 `2*(n/2+1)`개다. 역변환은 이 관계가 반대다. 파이프라인은 별도 출력을 요구하므로 `inplace=0`을 쓴다.
- 사용자 계산은 `task::prepare_checked(peer, ctx, bytes, fill)`로 감쌀 수 있다. `fill`은 `std::span<std::byte>`를 받아 `std::expected<std::size_t, axon::status>`로 실제 초기화한 바이트 수를 반환한다. 실패, 짧은 쓰기, 만료, 취소 시 프레임은 폐기한다. 예외는 호출자에게 전파한다. 이미 실행 중인 처리기는 중단 요청에 협조해야 한다.
- `send`의 성공은 큐 접수다. `ask`는 응답을 담을 future를 돌려준다. 큐가 가득 차거나 접수를 거절하면 원래 프레임을 계속 사용할 수 있다. `close`는 새 작업을 거절하고 이미 접수된 작업을 처리한다. 처리기가 받은 `Bytes`의 수명은 콜백 반환 때 끝난다. 별도 작업에 남길 데이터는 그 전에 소유 버퍼에 복사한다.

## 고정 연산 그래프

`<axon/task/graph.hpp>`의 [GraphPlan](../include/axon/task/graph.hpp)은 같은 정밀도의 여러 계획을 연결한다. 입력은 0부터 연속된 번호이며 `GraphValue::node(i)`의 i는 생성 시 넘긴 노드 목록의 인덱스다. 노드는 자동으로 위상 정렬된다. 순환, 맞지 않는 모양과 행 간격, 제자리 연산, 최종 출력이 여러 개인 그래프는 거부한다.

- `GraphPlan(nodes, slots, managed_budget)`은 1~64개의 동시 실행 슬롯을 지원한다. 복사본도 같은 슬롯을 사용한다. 중간 버퍼는 준비할 때 일괄 대여하고 마지막 소비가 끝난 영역을 다음 단계가 재사용한다. 호출자가 제공한 FFT 표는 계획 복사본을 모두 해제할 때까지 유지한다.
- `graph.input_counts()`는 입력별 최소 실수 원소 수, `workspace_bytes_per_slot()`은 계산 슬롯당 중간 버퍼 바이트다. `output_bytes()`는 호출자가 준비할 최종 출력 크기다. 관리 예산에는 그래프 메타데이터도 포함된다.
- `graph.execute<T>(ctx, inputs, output)`은 성공 또는 `GraphFailure`를 반환한다. 실패하면 출력은 폐기한다. `graph.prepare_frame<T>(peer, ctx, inputs)`는 최종 결과를 프레임에 쓴 뒤 계산 슬롯을 돌려준다. 프레임 전송은 호출자가 담당한다. [실행 및 실패 처리 예제](../tests/graph_test.cpp)
- `context{}`의 기한은 이미 지났다. 상대 기한은 `context::for_timeout`으로 만들고 처리 중인 외부 라이브러리 호출이 끝나면 기한과 취소를 다시 확인한다.

## 예산과 측정

`frame_pool`의 각 등급은 `{블록 바이트, 초기 개수, 최대 개수}` 순서다. 블록 크기는 64바이트의 배수다. 초기 개수와 최대 개수를 같게 두면 미리 할당한 만큼만 사용한다. 한 등급이 다 차면 다른 등급이나 힙을 사용하지 않는다. `request_slots`는 보관 중인 future까지 포함한다. 응답 직후 작업자가 promise를 해제하는 시간도 있으므로 연속 제출에는 여유 슬롯을 권한다.

하나의 `managed_budget`을 두 객체에 넘기면 관리 대상 저장 공간을 함께 제한한다. 큐 슬롯과 풀, 풀을 쓰지 않는 경우 AXON이 만든 힙 프레임의 본문과 소유권 정보, 요청의 공유 상태를 포함한다. 외부에서 제공한 버퍼, 사용자 처리기 할당, 스레드 스택, 네트워크 라이브러리 내부 메모리는 별도다. 총 RSS 한도는 운영체제에서 설정한다. 스레드가 종료된 뒤에도 프레임과 future가 살아 있으면 해당 예산이 유지된다. `budget->stats()`에서 현재 예약량과 최고치, 실패 횟수, 마지막 부족량을 확인한다.

Bulk의 UDS에서는 `shm_budget`이 별도로 공유 본문 크기를 제한한다. 송신 시 직접 생성한 봉인 프레임은 마지막 소유자가 놓을 때, 복사 전송은 전송이 끝날 때 예약이 풀린다. 서버는 티켓 예약부터 처리 종료 또는 기한 만료까지 예산을 잡는다. 송수신이 같은 프로세스에서 같은 예산 객체를 쓰면 양쪽 몫을 모두 확보해야 한다.

`trace_transfers=true`를 켜면 `peer.diagnostics()`가 누적값을 반환한다. YAML의 연결 설정에서도 같은 키를 쓸 수 있다. `path_for`는 준비 시점 예측이다. 실제 전송 시도는 `inline_uds`, `inline_rpc`, `shm_direct`, `shm_copied`, `rdma`에 나뉜다. `copy_bytes`는 AXON이 확인한 본문 복사량만 포함한다. `shm_prepare_ns`는 직접 생성에 든 전체 시간이며 `shm_mapping_ns`와 `shm_seal_ns`는 각각 생성·쓰기 매핑과 봉인·읽기 매핑 시간이다. `queue_ns`와 `dispatch_ns`는 큐 대기와 처리 시간의 합계다. 처리 중에 읽으면 카운터마다 관찰 시점이 다를 수 있다.

## Bulk의 SHM·RDMA 연결 재사용

서버가 `Hello`에서 `reusable_staging`을 알리면 Peer가 같은 서버 세대의 채널마다 보조 연결 하나를 보관한다. 이전 서버가 이 필드를 보내지 않으면 프레임마다 연결한다. 이전 클라이언트도 한 번 전송한 뒤 연결을 닫을 수 있다. 별도 사용자 설정은 필요 없다.

- 매번 `Reserve`로 새 티켓을 받고 SHM 또는 RDMA로 본문을 보낸 뒤, 수신 측이 준비를 확인한 경우에만 `Deliver`를 호출한다. 준비 ACK는 본문 수신 결과이며 애플리케이션 처리 결과는 `Deliver`에서 반환한다.
- 송신 측은 직전 프레임의 전송 시작부터 500ms 안에 다음 전송을 시작할 때만 보관한 연결을 사용한다. 요청이 실패하거나 대상이 바뀌면 해당 연결을 폐기한다. 이미 전송한 프레임은 자동으로 다시 보내지 않는다.
- 수신 측은 SHM 연결 최대 32개와 RDMA 스트림 최대 8개를 각각 관리하며, ACK 후 1초 동안 새 요청이 없으면 정리한다. 연결 수락 중 일시적인 파일 디스크립터 부족, 메모리 부족, 연결 중단 등이 발생하면 잠시 대기한 뒤 수락을 재개한다.
- SHM은 매번 소켓 경로와 소유자를 확인하고, 본문마다 봉인한 파일 디스크립터를 전달한다. 이전 본문 매핑은 별도의 수명을 유지한다. RDMA는 격리된 신뢰망에서만 사용한다. rsocket과 설정한 `rdma_pool`의 수신 버퍼를 재사용한다. 하드웨어 메모리 등록은 rsockets 라이브러리에서 관리한다. AXON은 임의의 사용자 배열을 등록하거나 직접 원격 쓰기 권한을 제공하지 않는다.

[SHM 시험](../tests/shm_test.cpp)은 수락 중 자원 부족, 유휴 연결, 티켓 거절과 재사용을 확인한다. [RDMA 시험](../tests/rdma_test.cpp)은 장치 없이도 길이와 수신 버퍼, 승인 조건을 검사한다. 실제 전송을 확인하려면 RDMA 빌드에서 전용 시험 주소와 포트를 `AXON_RDMA_SMOKE_IPV4`, `AXON_RDMA_SMOKE_PORT`에 설정하고 `ctest --test-dir build -R '^rdma_hardware$' --output-on-failure`를 실행한다.

[64 KiB 왕복 측정과 재현 절차](../benchmarks/shm-session-20261227/README.md)에서 프레임을 미리 봉인한 경로와 매번 복사해 봉인한 경로를 비교할 수 있다.

## 실험용 공유 슬롯

`-DAXON_WITH_SHM_SLOTS=ON`과 `axon::shm_slots`를 명시한다. 기존 Bulk v1의 봉인 프레임과 별개인 전용 경로다. 보드에서 읽기 전용 보호와 프로세스 장애 테스트를 먼저 실행한다.

```sh
cmake -S . -B build/local -DAXON_WITH_SHM_SLOTS=ON
cmake --build build/local --target axon_shm_slots_test -j2
ctest --test-dir build/local -R '^shm_slots$' --output-on-failure
```

양쪽 애플리케이션이 서로 신뢰하고 별도로 인증한 같은 UID의 Linux 프로세스에서만 사용한다. 신뢰할 수 없는 생산자가 내용을 바꾸거나 소비자가 종료된 대여의 뷰를 고의로 보관하는 행위를 막아 주지 않는다. 소비자는 파일 전체에 대한 읽기 권한을 가진다. 서로 다른 접근 권한의 데이터를 하나의 매핑에 섞지 않는다.

1. `socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair)` 등으로 전용 연결을 준비한다. `<axon/net/shm_slots.hpp>`의 `TrustedSlots(fd, role, options, ctx)`를 양쪽에서 동시에 생성한다. 전달한 fd는 실패한 경우에도 라이브러리가 닫는다.
2. 한쪽은 `SlotRole::producer`, 다른 쪽은 `SlotRole::consumer`를 지정한다. `SlotOptions{slots, slot_bytes, shm_budget}`에서 두 크기가 일치해야 한다. 각 측은 전체 매핑인 `slots * (64 + round_up(slot_bytes, 64))` 바이트를 자기 예산에서 선점한다. 최대 32개, 슬롯당 32MiB, 전체 64MiB까지다. Linux의 memfd, `F_SEAL_FUTURE_WRITE`, `/proc/self/fd`가 필요하다. 협상 실패 시 생성자가 예외를 던진다.
3. 생산자가 `publish(ctx, bytes, fill)`로 쓴 다음 소비자가 `consume(ctx, handler)`로 읽는다. 생산자는 지정한 범위 전체를 채워야 한다. 콜백 밖으로 쓰기나 읽기 뷰를 넘기지 않는다. 소비자의 마지막 읽기가 끝난 뒤에만 ACK를 보낸다. 생산자의 `acknowledge(ctx)`가 동일한 세대·슬롯·순번·길이를 확인해야 해당 슬롯을 다시 쓸 수 있다. 한쪽 객체에서 동시에 여러 연산을 시작하면 `busy`다.
4. ACK 유실이나 변조, 처리 중 예외, 대기 시간 만료 등으로 `quarantined()`가 참이면 새 연결과 새 매핑을 만든다. 이전 세대에 미확인 작업이 남을 수 있다. 처리 결과가 불분명한 요청은 자동으로 재전송하지 않는다.

순번은 1부터 시작하며 DATA와 ACK에서 64비트 전체를 검증한다. 공유 메모리의 쓰기 완료 표식만 하위 32비트를 사용하므로 32비트 장치에서도 잠금 없는 원자 연산으로 전달할 수 있다. 순번이 2³²에 도달하면 표식 0도 유효하다. 한 슬롯의 다음 표식은 직전 표식에서 슬롯 개수(1~32)만큼 진행하며, ACK를 받은 슬롯만 다시 쓴다. 양쪽 모두 이 방식을 지원해야 2³² 경계를 넘을 수 있다. 구버전과 연결할 때는 그 전에 대여를 모두 회수하고 새 세대를 만든다. 새 구현에서 `UINT64_MAX`는 종료용으로 남겨 둔다. 이 값에 도달하면 신규 발행은 `closed / not_sent`로 거부하며 남은 ACK를 회수한 뒤 다시 연결한다.

실행 예는 [파이프라인 테스트](../tests/pipeline_test.cpp)와 [프로세스 간 대여 테스트](../tests/shm_slots_test.cpp)에서 확인할 수 있다.


## 여러 작업자에게 보내기

`AXON_WITH_SHM_SLOTS=ON`에서 `axon::shm_slots`를 링크하고 `<axon/net/slot_hub.hpp>`를 포함한다. [SlotHub](../include/axon/net/slot_hub.hpp)는 연결을 마친 유휴 생산자 1~32개를 받아 구독자마다 작업자 한 개와 1~32칸 대기열을 만든다. 여러 스레드가 동시에 `publish(ctx, frame, outcomes)`를 호출할 수 있다. 호출마다 구독자 수와 같은 길이의 독립 결과 배열을 제공한다.

발행이 성공해도 구독자별 결과를 반드시 확인한다. 한 대기열만 가득 차면 해당 구독자만 `busy / not_sent`가 된다. 발송 후 ACK를 확인하지 못하면 `uncertain`으로 보고하며 자동 재전송하지 않는다. 호출은 모든 대상 결과가 준비되면 끝난다. 구독자마다 전용 매핑에 한 번 복사한다. 구독자는 생성 시 고정되며 연결을 교체할 때 새 허브를 만든다. [다중 발행·취소·종료 시험](../tests/slot_hub_test.cpp)
