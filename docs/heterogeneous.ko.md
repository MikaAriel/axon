# AXON CPU·GPU 공동 계산 실험

고정된 행렬 W에 입력 X를 반복해서 곱할 때 출력 행을 두 장치로 나눈다.
W의 앞부분을 GPU에 한 번 올리고 뒷부분은 CPU에 둔다. 각 장치는 자기 행의
내적 전체를 계산한다. K 방향 분할이나 장치 간 부분합은 없다. 출력은 호스트의
연속된 행렬 한 개다. 이 기능은 소스 빌드용 C++ 실험이며 기본값은 꺼짐이다.
기존 Runtime, ArrayContext, NumericPlan, C ABI, Python wheel의 호출 규약은 유지된다.

## 빌드와 최소 실행

```bash
cmake -S . -B build-hce -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON -DAXON_WITH_HETEROGENEOUS=ON \
  -DAXON_WITH_CUDA=ON -DAXON_WITH_CUDA_OPS=ON
cmake --build build-hce --parallel 2
ctest --test-dir build-hce --output-on-failure -R '^(heterogeneous|residency|split_attention|shard_planner)$'
# 전용 시험 GPU가 준비된 환경에서만 실행
build-hce/axon_heterogeneous_test --gpu
build-hce/axon_residency_test --gpu
build-hce/axon_split_attention_test --gpu
```

CPU 전용 환경에서는 두 CUDA 옵션을 끄고 GPU 시험을 생략한다.
CMake에서 소스 트리를 추가한 뒤 실행 파일에 `axon::heterogeneous`를 연결한다.
설치 SDK 및 wheel에서 이 실험 모듈을 배포하지 않는다.

```cpp
#include <axon/heterogeneous.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace axon::hetero;
    std::array<float, 8> w{1,2,3,4,5,6,7,8};
    std::array<float, 2> x{1,2};
    std::array<float, 4> y{};
    RowEngine engine({.device=0, .limits={.physical_bytes=64u<<20}});
    RowPlan plan(engine, {4,2,1,32}, {.cpu_rows=2}, std::as_bytes(std::span(w)));
    auto counters=plan.execute<float>(x,y);
    for (float v:y) std::cout << v << ' ';  // 5 11 17 23
    auto key=plan.weights(Shard::gpu).key;
    std::array<float,1> replacement{2};
    auto updated=plan.update_weights(Shard::gpu,key,0,std::as_bytes(std::span(replacement)));
    plan.execute<float>(x,y);  // 6 11 17 23
    return updated.version==key.version+1 && y[0]==6 && counters.fences==1 ? 0:1;
}
```

- `Product{M,K,N,bits}`는 W[M,K] × X[K,N] → Y[M,N]이다. FP32와 FP64를
  지원한다. CPU 전용은 `RowEngine{}`과 `cpu_rows=M`, GPU 전용은 장치를 지정하고
  `cpu_rows=0`을 쓴다. 장치를 지정하지 않은 GPU 요청은 실패한다.
- W는 연속된 행 우선 자료의 스냅숏이다. X의 선택적 행 간격은 원소 단위이며
  슬라이스 크기는 정확히 (K−1)×stride+N이다. Y는 M×N개 연속 원소다.
  스칼라 정렬, 자료형, 크기, 범위 중복을 검사한다. 포인터의 실제 수명은 호출자가 보장한다.
- 직접 생산할 때는 `plan.buffer<float>(false)`에 입력을 쓰고 `plan.execute_bound()` 후
  `plan.buffer<float>(true)`를 읽는다. 이 뷰는 계획에 종속된다. 입력과 출력 중
  한쪽만 내부 슬롯으로 바인딩할 수 없다. 갱신·계산·해제 중에는 뷰에 접근하지 않는다.
- 하나의 엔진은 한 번에 한 작업만 허용한다. 다른 호출은 대기 없이 거부될 수 있다.
  CPU SIMD 또는 기존 단일 스레드 BLAS 계획과 CUDA 전용 스트림을 재사용한다.
  GPU 전송과 cuBLAS 실행을 먼저 제출하고 CPU를 호출 스레드에서 실행한다.
  `Schedule::worker`는 준비 단계에서 별도 CPU 스레드를 만든다.
  `Schedule::serial`은 순차 대조군이다. cuBLASLt 요청은 기존 엔진의 호환성 검사와
  cuBLAS 대체 규칙을 따른다.
- `Exchange::dma`는 고정 호스트 버퍼를 쓴다. `allow_mapped`와 `Exchange::mapped`는
  지원 장치에서 GPU가 호스트 슬롯을 직접 읽고 쓰게 한다. H2D·D2H 카운터가
  0이어도 물리 트래픽이 발생할 수 있다. `Exchange::gdr`는 이전
  [PCIe 모듈](../src/pcie_gdr.hpp)의 공식 GDRCopy 매핑을 사용한다. 별도 빌드 옵션과
  64 KiB 이상의 BAR 예산, 작은 입력, 매핑 성공이 필요하다. 준비 중 지원이 확인되지
  않으면 DMA로 돌아간다. 실제 선택은 `actual()`로 확인한다. 제출 후 오류에는
  재실행하지 않는다. 계산 실패 시 엔진과 출력 뷰를 폐기한다. 완료나 매핑 해제가
  불확실하면 해당 메모리와 예산을 프로세스 종료까지 격리한다.
- `weights`, `update_weights`, `weight_stats`로 [상주 데이터](residency.ko.md)를
  관리한다. 샤드 시작 상대 바이트로 원소 경계에 맞춘 구간 하나를 갱신한다.
  서로 다른 샤드를 동시에 바꾸는 트랜잭션은 없다. 다음 GPU 읽기 전에 바뀐 구간만
  복사한다. 동일한 이전 키는 거부된다. W의 복사와 동기화는 샤드 통계에서,
  X·Y 교환은 `Run`에서 센다. 준비 시 복사량은 `storage().weight_upload`다.
  메모리 한도는 엔진 내 계획이 공유한다. UMA에서는 CPU·장치 할당 합에
  `physical_bytes`를 적용한다. 제어 객체·드라이버·페이지 반올림은 별도다.

## 선택과 검증

`select(observations, limits, expected_calls)`는 호출자가 만든 같은 조건의 관측값에서
인덱스를 고른다. 실행 정책을 자동으로 변경하지 않는다. 전송과 결합을 포함한 p50의
80%, p99의 20%, 호출당 준비 비용을 합한다. 유효한 단일 장치가 있으면 분할 후보는
p50이 더 짧고 p99가 증가하지 않으며 합산 비용이 5% 넘게 낮아야 한다.
기간이나 메모리 조건이 바뀌면 다시 평가한다. 새 엔진을 만들어야 하는 경우
해당 초기화 비용도 `setup_ns`에 넣는다. 여러 계획을 직접 측정해 고르는 탐색 비용은
별도다. 이미 측정한 관측값의 재사용을 권장한다. 기한 준수를 보장하지 않는다.

`trace=true`는 별도 진단용이다. CPU 구간과 GPU 제출·완료·호스트 결합 시각은
호출 시작 기준 ns다. CUDA 이벤트 사이 시간에는 전송과 스트림 공백도 포함된다.
`overlap_lower`는 이벤트 시간에서 CPU 구간 밖에 있을 수 있는 시간을 뺀 보수적
교집합 추정치다. SM 사용률, 메모리 대역폭, 두 산술 커널의 동시 실행 시간은 알 수 없다.

[분할 Attention](split-attention.ko.md) · [llama.cpp 측정](llama-baseline.ko.md) ·
[두 작업자 배치](shard-planner.ko.md) · [네 장치 측정 자료](../benchmarks/heterogeneous-20261228/)
