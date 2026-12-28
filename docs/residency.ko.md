# CPU·GPU에 상주하는 행렬의 버전 관리

[`axon::hetero::Resident`](../include/axon/residency.hpp)는 행 우선으로 연속 저장한
FP32 또는 FP64 행렬을 한 번 복사한다. 생성 이후 원본 배열을 바꿔도 상주 데이터는
그대로 유지된다. CPU만 사용하면 호스트 저장소 하나를 둔다. AXON 내부에서 CUDA
엔진을 전달하면 그 엔진의 고정 호스트 저장소와 장치 저장소를 하나씩 확보하고
첫 업로드가 끝난 뒤 생성자를 반환한다.

```cpp
#include <axon/residency.hpp>
#include <array>
#include <cassert>

void example() {
    std::array<float, 4> w{1, 2, 3, 4};
    axon::hetero::Resident matrix(2, 2, 32, std::as_bytes(std::span(w)));
    auto key = matrix.key();
    std::array<float, 1> patch{8};
    key = matrix.update(key, sizeof(float), std::as_bytes(std::span(patch)));
    auto reader = matrix.read(key);
    assert(static_cast<const float*>(reader.host())[1] == 8);
    reader.finish();
    matrix.release(key);
}
```

## 접근과 완료 시점

- `key()`의 `id`는 프로세스 안의 객체, `generation`은 저장소 세대, `version`은
  내용을 구분한다. 해제하면 세대가 바뀌고 다시 사용할 수 없다. 같은 모양의 다른
  객체나 이전 버전의 키로 접근하면 예외가 발생한다. `info()`에서 모양과 정밀도,
  복제 위치, 마지막으로 기록한 쪽, 동기화할 바이트, 읽기·쓰기 상태와 오류를 확인한다.
- 여러 호출자가 각각 `read(key)`로 같은 버전을 읽을 수 있다. 한 핸들을 여러
  스레드에서 동시에 조작하지 않는다. 읽는 동안 갱신과 해제는 거절된다.
  `host()`와 `device(bulk)`의 포인터는 읽기 전용이며 해당 핸들이 끝날 때 만료된다.
  GPU 작업은 등록한 엔진의 지정한 스트림에만 제출한다. 호출자가 같은 스트림의 다른
  제출과 캡처를 조정한다. `finish()`는 사용한 스트림별 완료를 확인한 뒤 반환한다.
  소멸자도 완료를 기다리지만 예외를 전달할 수 없으므로 결과 사용 전에 직접 호출한다.
- `update`는 호스트에서, `write_device`는 GPU에서 단독으로 기록한다. 시작 위치와
  길이는 바이트 단위이며 원소 경계에 맞아야 한다. GPU는 요청 범위 안에만 기록하고
  `commit()`이 반환한 새 키를 사용한다. 완료를 확인하기 전에는 버전을 올리지 않는다.
  연속해서 바꾼 겹치거나 인접한 구간을 합치고 반대편을 요청할 때 그 구간만 복사한다.
- `readback`은 전체 결과를 외부 호스트 배열에 복사한다. GPU가 있으면 장치의
  오래된 구간을 먼저 갱신한 다음 전체를 고정 호스트 저장소로 내려받는다. 완료가
  확인된 뒤에만 외부 배열을 변경한다. 최신 호스트 값을 읽기만 할 때는 `host()`를 쓴다.
- 미확정 GPU 쓰기를 버리거나 전송·동기화가 실패하면 해당 객체의 사용을 중단한다.
  실패한 전송을 다시 제출하지 않는다. 남은 작업의 완료도 확인할 수 없으면 저장소와
  예산을 프로세스가 끝날 때까지 격리한다.

## 메모리와 전송량 해석

`MemoryLimits`는 객체별 한도다. 여러 상주 객체와 작업 버퍼의 총량도 제한하려면
같은 `ResidencyBudget`을 공유한다. CPU와 장치가 물리 메모리를 공유하는 환경에서는
`physical_bytes`에 공통 상한을 지정한다. 고정 호스트 바이트는 CPU 한도와 고정 한도에
모두 적용하되 물리 합계에는 한 번만 포함한다. 예를 들어 1 MiB의 행렬을 두 곳에
유지하면 CPU 1 MiB, 고정 1 MiB, 장치 1 MiB, 물리 합계 2 MiB를 예약한다.

`stats()`는 현재 저장소 바이트와 누적 전송·복사량을 제공한다. `h2d_bytes`와
`d2h_bytes`는 완료를 확인한 전송, `local_bytes`는 최초 복사와 호스트 갱신·내보내기,
`synchronizations`는 오류 처리 중 호출까지 포함한 명시적 동기화 횟수다.
`allocations`는 행렬 데이터 버퍼 할당 횟수다. 호출자의 연산과 전달한 GPU 작업의
별도 전송, 관리 정보, 페이지 올림, 드라이버 내부 할당과 동기화는 집계에서 제외한다.
실패한 작업에서 실제로 전송된 일부 바이트는 확정할 수 없다.

[테스트](../tests/residency_test.cpp)는 기본 실행으로 CPU와 지연 전송 모의 엔진을
검사한다. CUDA 빌드에서는 `--gpu`로 실제 엔진의 부분 갱신, GPU 쓰기와 전체 읽기를
검사한다. 모의 검사만으로 실제 장치의 전송 성능이나 처리량을 판단할 수 없다.
