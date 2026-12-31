# 스레드 간 요청 풀과 큐 검증 · 2026-12-25

[설정 방법](../docs/guide.ko.md#스레드별-풀과-요청-저장소) · [측정 코드](../tests/request_bench.cpp) · [계측 및 시간 표본 480개](requests-kvm-20261225.csv)

Linux x86-64 KVM, GCC 13.3 Release, vCPU 18에서 송신하고 21에서 응답했다. 각 구현에 미리 확보한 FIFO 8칸을 두고 1 KiB 프레임 8개를 제출한 다음 응답 8개를 모두 읽었다. 수신자는 첫 바이트를 반환한다. 각 구현을 4묶음 예열하고, 구현별 64묶음(512건)을 한 표본으로 측정했다. 한 번 실행할 때 20개 표본에서 구현 순서를 순환했다. 독립 실행 3회씩 총 60개 표본을 비교했다.

| 구현 | 요청당 C++ new | 건당 시간 중앙값 (µs) | p95 (µs) | 힙보다 빠른 쌍 |
|---|---:|---:|---:|---:|
| 일반 힙 | 4 | 4.279 | 5.376 | 기준 |
| 공유 프레임 풀 | 2 | 4.059 | 4.509 | 52/60 |
| 공유 프레임 풀과 요청 풀 | 0 | 4.013 | 4.410 | 56/60 |
| 전용 프레임 풀과 요청 풀 | 0 | 4.095 | 4.596 | 52/60 |

- 시간은 `measurement=timing`에서 표본별 전체 경과 시간을 512로 나눈 값의 중앙값과 선형 보간 p95다. 8건이 겹치는 동안의 처리 비용이다. 단건 직렬 왕복 지연이나 개별 요청의 p95로 해석할 수 없다. 같은 표본 번호에서 구현을 짝지었다. CPU는 물리적으로 독점하지 않았다.
- `measurement=bench`는 별도 프로세스에서 송수신 스레드를 포함한 전역 C++ `operator new` 호출을 센다. 배열과 정렬 할당을 포함한다. 4개 구현 각각 30,720건에서 같은 호출 수가 관찰됐다. 초기화, 사용자 핸들러 내부의 임의 할당, C 라이브러리의 malloc, 네트워크 경로까지 무할당임을 보장하지 않는다.
- 큐는 기존에도 슬롯을 시작할 때 확보했다. 이번 변경으로 크기를 선택할 수 있다. 7칸짜리 큐에 7,000회 넣고 받는 순서 검사도 추가 할당 없이 통과했다. [요청 저장소](../src/net/request_pool.hpp)는 `std::promise`의 할당자를 통해 응답 상태와 결과를 같은 256 B 블록에 둔다. 마지막 상태 해제 시 반납한다. 프레임 8개와 요청 9칸을 사전 할당했다. 요청 풀은 처리 중인 스레드와 수신자가 함께 참조하는 수명을 고려했다.
- 전용 모드에서는 시간 측정 30,720건의 교차 반납을 4,078번에 수거했다. 같은 스레드에서만 처리하는 [풀 자체 측정](local-pool.ko.md)과 선택 순서가 달랐다. 자동 튜닝은 입력 크기·동시 사용량과 실제 허용 CPU에서 다시 비교한다.

## 재현

Bulk 의존성이 설치된 AXON 루트에서 실행한다. CPU 번호를 실행 환경에 맞게 변경한다. 시간 전용 빌드는 `new_calls` 열을 비워 둔다.

```bash
cmake -S . -B build-peer -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=ON -DAXON_WITH_MDNS=OFF
cmake --build build-peer --parallel 2
cmake --build build-peer --target axon_request_timing
ctest --test-dir build-peer --output-on-failure
for n in 1 2 3; do
    for m in timing bench; do
        taskset -c 18,21 "./build-peer/axon_request_$m" > "$m-$n.csv"
    done
done
```

## 확인 범위

- 경량 빌드는 x86-64, QEMU Cortex-A7 및 Cortex-A53, x86-64 ASan·UBSan에서 각각 16개 통과. Bulk는 26개 통과, RDMA 장치 검사 1개 건너뜀. RDMA·mDNS·PostgreSQL 비활성 구성이다. 별도 Bulk ASan·UBSan 검사 7개도 통과했다.
- 단일 CPU 및 두 CPU에 제한해 `request_pool`, `request_allocations`, `completion`, `local_pool`, `runtime`을 각각 20회 반복했다. [요청 수명 테스트](../tests/request_pool_test.cpp)는 별도 ThreadSanitizer 실행 3회를 통과했다. TSAN 검사 프로세스에만 `setarch x86_64 -R`을 사용했다.
- [독립 future 검사](../tests/completion_test.cpp)는 gRPC 없이 ARM에서도 실행했다. 교차 스레드 결과 전달과 생성자 소멸, 중단된 promise, 미수거 future, 오류 전달을 검증했다. 실제 ARM 보드 성능과 네트워크 내부 메모리는 측정하지 않았다.
