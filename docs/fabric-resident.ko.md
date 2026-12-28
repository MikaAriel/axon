# Fabric 작업자의 상주 데이터와 요청 기록

[`ResidentStore`](../include/axon/fabric_resident.hpp)는 한 작업자 프로세스에
FP32·FP64 행렬을 보관한다. 인증한 세션마다 저장소와 `RequestJournal`을 구분한다.
전송 계층이 상대의 신원과 접근 권한을 확인하고, 데이터의 바이트 순서와 형식도
송수신자가 미리 합의한다. `payload_checksum`은 전달한 바이트 전체의 64비트
FNV-1a 값이다. 전송 중 손상 검사에 쓰며 인증 기능은 없다.

## 등록과 재사용

```cpp
#include <axon/fabric_resident.hpp>
#include <array>

void worker_example() {
    using namespace axon::fabric;
    ResidentStore store;
    std::array<float, 4> data{1, 2, 3, 4};
    auto payload = std::as_bytes(std::span(data));
    ObjectSpec shard{1, 7, 2, 2, 32, true, false, payload_checksum(payload)};
    auto upload = store.submit(shard, payload);
    auto key = upload.wait();
    auto reader = store.read(key);
    const auto* weights = static_cast<const float*>(reader.host());
    // 이 핸들이 유효한 동안에만 weights를 읽는다.
    (void)weights;
    reader.finish();
    store.release(key);
}
```

- `put`은 동기식으로 등록한다. `submit`은 호출자의 데이터를 전용 슬롯에 먼저 복사한다.
  이후 작업자 스레드가 체크섬을 확인하고 [Resident](residency.ko.md)를 생성한다.
  진행 중인 한 건과 다음 한 건까지 두 슬롯을 사용할 수 있다. 두 슬롯이 모두 사용
  중이거나 같은 ID가 아직 등록 중이면 새 요청을 거절한다.
- `wait()`가 반환한 객체 ID·세대·버전·전체 체크섬을 함께 보관한다. 재등록하면 같은
  ID와 버전이어도 세대가 달라진다. `cancel()`이 참이면 게시 전에 취소한 것이다.
  진행 중인 DMA는 완료를 확인한 뒤에만 저장소를 반납한다. 저장소 소멸 시 미완료
  작업을 취소하고 스레드를 회수한다. 업로드 핸들은 그 후에도 완료 상태를 조회할 수 있다.
- 기본 객체는 읽기 전용 조각이다. 중간 결과는 `immutable=false`로 등록한 다음
  `update(key, offset, patch, payload_checksum(patch))`로 바꾼다. 위치와 길이는
  바이트 단위로 원소 경계에 맞춘다. 갱신하면 버전을 올리고 전체 내용의 체크섬을
  새로 계산한다. 다음 장치 읽기에는 바뀐 구간만 업로드한다.
- 장치 사본을 쓰려면 엔진을 전달하고 `device=true`로 등록한다. `write_device`로
  받은 범위 안에만 기록한다. `commit()`이 실행 완료와 바뀐 구간의 호스트 복사를
  확인한 뒤 새 키를 반환한다. 읽기와 쓰기 핸들을 완료 확인 스레드로 옮길 수 있다.
  포인터는 같은 엔진의 지정 스트림에만 전달하고 호출자가 해당 스트림 사용을 조정한다.
  외부 입력·출력 버퍼도 완료까지 유지한다. 미확정 쓰기를 버린 객체는 사용을 중단한다.
- 읽기 핸들이 여러 개면 마지막 핸들까지 종료해야 변경·해제할 수 있다. 저장소를
  먼저 닫아도 빌린 데이터는 핸들이 보유한다. 완료를 확인하지 못한 DMA의 내부
  저장소와 예약은 프로세스 종료까지 격리된다.

## 메모리 한도

`StoreLimits.memory`는 모든 상주 객체와 전송용 슬롯이 공유하는 한도다.
고정 메모리는 CPU 메모리에 포함한다. 물리 합계에는 CPU와 장치 바이트를 더한다.
`registration_bytes`는 비동기 슬롯에 동시에 보관할 수 있는 데이터의 총량이다.
두 슬롯 각각에 적용하지 않는다. 이 한도 자체로 OS 페이지 고정이나 UCX·RDMA 등록이
이뤄지지는 않는다. 실제 GPU 고정 메모리는 별도 `pinned_bytes` 한도에도 적용한다.

예를 들어 1 MiB 객체 두 건을 비동기 등록하는 동안 슬롯 두 개와 먼저 준비한
장치 객체 한 건이 동시에 살아 있으면 CPU 3 MiB, 고정 1 MiB, 장치 1 MiB,
물리 합계 4 MiB 및 슬롯 한도 2 MiB가 필요하다. `stats()`에서 현재량과 최고치를
확인한다. 호출자 버퍼, 자료구조 관리 비용, 드라이버·라이브러리 내부 할당, 하드웨어
등록 비용과 다른 세션의 메모리는 별도다. 요청 결과의 예산도 별도로 설정한다.

## 중복 요청과 ACK

`RequestJournal(max_entries, max_result_bytes)`는 한 번에 한 임대 번호를 사용한다.
임대 번호와 요청 ID는 양수이며 한 임대 안에서 새 ID는 증가해야 한다.
작업자에 처음 도착하는 요청의 순서를 전송 계층에서 보장한다.
`fingerprint`에는 연산, 입력 데이터의 전체 키, 범위와 가변 입력의 식별 정보를 포함한다.

| 상태 | 작업자가 할 일 |
|---|---|
| `missing` | 이 세션에 해당 요청의 제출 기록이 없다. 제출 전 거절 여부도 전송 계층에서 확인한다. |
| `accepted` | `begin(id, fingerprint)`을 최초로 성공한 호출 한 건만 연산을 제출한다. |
| `submitted` | 이미 접수했다. 결과 조회를 기다리며 연산을 다시 제출하지 않는다. |
| `completed` | `complete(id, bytes)`로 저장한 읽기 전용 결과를 응답한다. 응답이 끊기면 같은 임대에서 `lookup(id)`로 찾는다. |
| `failed` | `fail(id)`로 실패를 확정했다. 같은 요청은 재실행하지 않는다. |
| `acknowledged` | 수신 확인 후 `ack(id)`가 결과 참조를 놓는다. 다른 사용자가 보유한 결과는 마지막 참조가 사라져야 예산이 반환된다. |
| `retired` | 정리된 번호 또는 이미 지난 번호다. 결과를 재구성하거나 같은 번호로 실행하지 않는다. |

기록이 가득 차면 ACK를 받은 항목만 정리한다. 마지막으로 수락한 번호를 기억해
지운 요청의 재실행을 차단한다. 처리 중인 요청이 없을 때 `retire(lease)`를 호출하면
확인되지 않은 완료·실패 기록까지 폐기하고 더 큰 임대 번호만 허용한다.
결과 저장 예산이 부족해 `complete`가 실패하면 요청은 `submitted`로 남는다.
기존 결과를 다시 저장하거나 `fail`로 종료한다. 연산을 다시 실행하지 않는다.

기록은 프로세스 메모리에만 있다. 작업자 재시작 후에는 새 세션을 사용한다.
연결이 끊긴 뒤 새 프로세스의 `missing`만으로 이전 작업의 실행 여부를 판단할 수 없다.
[회귀 시험](../tests/fabric_resident_test.cpp)은 CPU와 지연 전송 모의 엔진으로
취소, 수명, 예산, 부분 갱신 및 중복 요청을 검사한다.
