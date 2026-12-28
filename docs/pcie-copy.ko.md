# 실험용 CPU ↔ GPU 전송 슬롯

`axon::pcie::Slot`은 64비트 Linux, CUDA Driver API, SM 7.0 이상을 위한 단일 소유자 C++ 실험이다.
기본 빌드, Python wheel, 자동 프로파일과 실시간 정책은 이 슬롯을 선택하지 않는다.
[실측·재현 절차](../benchmarks/pcie-20261228/README.md)에서 장치, 크기, 방향별 완료 시간을 먼저 확인한다.

기존 [CUDA 엔진](../src/cuda_engine.cpp)은 복사할 포인터와 소유권을 매번 검증하고 CUDA DMA를 제출한다.
[파이프라인](../src/cuda_pipeline.cpp)의 pinned·duplex,
[배열 그래프](../src/array_graph.cpp)의 staged·chained·replay,
[Python 정책](../python/_axon_transfer.py)과 [배열 전송 카운터](../src/array.cpp)는 그대로 동작한다.
새 슬롯은 그 경로에 매핑한 주소를 주입하지 않는다. 입력과 출력 주소는 슬롯이 직접 소유한다.

## 빌드와 실행

```sh
cmake -S . -B build-pcie -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_PCIE=ON -DAXON_CUDA_ROOT="$CUDA_HOME" \
  -DAXON_WITH_GDRCOPY=ON -DAXON_WITH_CUDA_BATCH_COPY=ON
cmake --build build-pcie --target axon_pcie_bench axon_pcie_faults \
  axon_pcie_wc_test axon_pcie_gdr_test axon_pcie_gdr_stub_test
ctest --test-dir build-pcie -R '^pcie_' --output-on-failure
```

세 옵션은 기본 OFF다. `AXON_WITH_PCIE`만 켜면 cuda.h와 실제 CUDA 드라이버로 컴파일한다.
별도 CUDA 언어 컴파일러나 cuBLAS 의존성이 없다. CMake의 `axon::pcie` 타깃을 직접 연결한다.
GDRCopy 2.4 이상 헤더와 라이브러리가 없으면 경고와 함께 DMA 대체 경로를 빌드한다.
로컬 빌드는 `GDRCOPY_INCLUDE_DIR`, `GDRCOPY_LIBRARY`로 지정할 수 있다.
동적 연결한 libgdrapi 자체가 배포 환경에 빠지면 로더가 시작을 거부하므로 그 환경에서는 옵션을 끈다.

## 사용 예

```cpp
#include <axon/pcie.hpp>
#include <algorithm>
#include <stdexcept>

void send(std::span<const std::byte> message, axon::pcie::Slot& slot,
          axon::pcie::DeviceStep operation) {
    using namespace axon::pcie;
    constexpr auto path = Path::gdr;
    auto input = slot.input(path);
    if (message.empty() || message.size() > input.size()) throw std::length_error("size");
    std::ranges::copy(message, input.begin());
    auto timing = slot.apply(Direction::ping, path, message.size(), operation);
    auto result = slot.output(path).first(message.size());
    // Consume result before reusing the slot. timing.actual identifies the route.
    (void)timing;
    (void)result;
}

axon::pcie::Slot make_slot() {
    return axon::pcie::Slot({.device=0, .capacity=65536, .pinned_limit=131072,
                             .device_limit=196608, .bar_limit=65536});
}
```

- 미리 준비한 슬롯에 생산자가 직접 쓰면 예제의 host 복사도 생략한다. `apply`는 준비한 연산을 한 번 호출한다.
  [회전 예제와 실패 시험](../tests/pcie_faults.cpp)의 `rotate`가 실제 호출 규약을 보인다.
  콜백은 받은 CUDA 스트림에서 입력을 읽고 같은 길이의 출력을 전부 기록해야 한다.
  포인터 보관, 별도 스트림, 컨텍스트 변경, 재진입과 슬롯 파괴는 허용하지 않는다.
  연산 자체의 자원도 완료 시점까지 유지한다. 예외가 나면 외부 자원을 파괴하기 전에 슬롯부터 닫는다.
- `execute`는 비교용 항등 커널을 쓴다. H2D는 장치에 결과를 남기고 D2H는 초기화된 길이까지 읽는다.
  `ping`은 호스트까지 반환한다. mapped ping은 호스트에 직접 쓰므로 장치 결과가 무효화된다.
  `seed_device`와 `inspect_result`는 시험 데이터 준비·검사용이다.
- 한 스레드에서 생성, 사용, `close()`까지 마친다. 닫으면 모든 뷰가 만료된다.
  준비 실패나 미지원 조건에서는 제출 전에만 pinned 경로로 바꾼다. 실제 복사, 커널, 콜백,
  이벤트에서 오류가 나면 슬롯은 추가 요청을 거절한다. 닫을 때 스트림을 비우고 매핑과 메모리를 해제한다.
  명시적 `close()`로 해제 오류를 확인한다. 컨텍스트 자체가 유실되면 정상 해제를 보장할 수 없다.

## 경로와 제한

| 요청 | 동작과 제한 |
|---|---|
| staged | 일반 호스트 메모리와 pinned 슬롯 사이에 방향별 CPU 복사를 추가한다. |
| pinned | 사전 할당한 pinned 메모리와 장치 사이에 비동기 DMA를 제출한다. |
| mapped | GPU가 매핑된 pinned 입력 또는 출력을 한 번 접근한다. 기본 PTX는 16바이트 벡터와 바이트 꼬리를 처리한다. 반복 접근의 성능은 별도 확인이 필요하다. |
| gdr | [공식 GDRCopy](https://github.com/NVIDIA/gdrcopy/tree/v2.7)의 `gdr_copy_to_mapping`으로 첫 64KiB 이내 H2D를 수행한다. D2H와 더 큰 요청은 pinned DMA로 보낸다. |
| avx2 / avx512 / movdir64b | GDRCopy가 반환한 유효 WC 매핑에 한정한다. CPU 기능과 필요한 XCR0 상태를 확인한다. 목적지 64바이트 정렬, 전체 캐시 라인, 범위·겹침 검사를 통과해야 쓰고 SFENCE로 마친다. 실패한 조건은 메시지 전체를 DMA로 처리한다. |
| batch | 빌드와 슬롯의 batch 옵션을 함께 켠다. CUDA 12.8 이상 헤더와 실행 드라이버에서 호환 심벌을 조회한다. 12.x와 13.x 호출 규약을 구분한다. 한 메시지를 최대 네 개의 독립 범위로 나눈다. |

GDRCopy는 전용 할당의 64KiB 정렬된 첫 페이지에만 적용한다. SYNC_MEMOPS를 설정하고 드라이버가 반환한
매핑의 주소, 길이, 페이지 크기와 WC 속성을 검사한다. 매핑은 슬롯이 보유한다. 이 구성요소의 GDRCopy
소유권은 동시 한 개로 제한한다. 외부 GDRCopy 사용자와도 직렬화한다. 캐시 교체는 없다.
이전 연산 완료 후 CPU가 쓰고, 이후 CUDA 작업 제출과 이벤트 완료로 순서를 정한다.
[CUDA 메모리 순서 규약](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html#synchronization-and-memory-ordering)
상 CPU 저장 명령의 반환만으로 GPU 완료를 판단할 수 없다.
`cp.async`(SM80+)와 TMA(SM90+)는 장치 안의 global·shared 전송 후보로 남겼다.
이 시험은 공유 메모리 재사용이 없는 한 번의 소비를 측정한다.

용량 C는 1바이트부터 1GiB까지다. 준비 시 일반 호스트 2C, pinned 2C, 장치
`max(C,65536)+65535+C` 바이트를 요청한다. 실험용 혼합 모드는 pinned와 장치에 각 256KiB를 더한다.
한도는 요청한 버퍼 바이트 기준이며 페이지 반올림, 드라이버의 컨텍스트·모듈·이벤트·내부 할당,
사용자 연산의 별도 공간을 포함하지 않는다. BAR 한도는 요청한 매핑 길이이며 물리 BAR1 전역 예약을 보장하지 않는다.
`traffic()`은 성공한 요청의 논리 H2D와 D2H를 센다. mapped와 GDR 바이트는 그중 해당 경로를 거친 부분이다.
별도로 host 복사와 대체 횟수를 센다. 시험 준비·검증·경쟁 스트림은 제외한다.
정상 경로에서 AXON의 버퍼 재할당은 없다. 드라이버의 지연 초기화, OS 스케줄링과 이벤트 대기는 남으므로
하드 실시간이나 기한 충족을 보장하지 않는다.
