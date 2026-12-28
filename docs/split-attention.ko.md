# CPU와 GPU가 KV를 나누어 계산하는 어텐션 실험

[SplitAttention](../include/axon/split_attention.hpp)은 고정된 K·V와 마스크를 준비하고
호출마다 Q를 바꾼다. 한 프로세스에서 CPU가 토큰 앞부분을, 선택한 GPU 한 대가
뒷부분을 갖는다. 모델 가중치, 학습, KV 추가·축출, 자동 배치 정책은 이 실험의 범위 밖이다.

## 계산과 검증

점수는 `s = Q·K / sqrt(d)`다. 각 파티션은 해당 행에서 보이는 토큰을 모두 사용한다.
근사나 상위 토큰 선택 없이 다음 세 값을 FP32로 누적한다.

```text
m = max(s)
l = Σ exp(s - m)
z = Σ exp(s - m) V
```

CPU는 최대 128개 토큰을 한 번에 더하고 부분합을 이진 트리로 합친다.
가장 큰 가중치 뒤에 작은 항이 길게 이어질 때 생기는 누적 오차를 줄인다.
임시 공간은 준비 단계에서 할당해 모든 행에 재사용하고 호스트 예산에 포함한다.

두 파티션에 모두 유효한 토큰이 있으면 공통 최댓값으로 옮겨서 한 번만 정규화한다.

```text
M = max(m_cpu, m_gpu)
a = exp(m_cpu - M)
b = exp(m_gpu - M)
output = (a z_cpu + b z_gpu) / (a l_cpu + b l_gpu)
```

- 빈 파티션이나 전부 가린 행의 요약은 `(-∞, 0, 0)`이다. 한쪽만 비면 다른 쪽의
  `z/l`을 반환한다. 양쪽이 모두 비면 0을 쓴다. 무한대끼리 빼지 않는다.
- 마스크는 0 또는 1이다. `causal_start`를 지정하면 각 쿼리 위치 `i`에서
  `token <= causal_start + i` 조건도 적용한다. 인덱스는 분할 전 전체 KV 기준이다.
- 가린 토큰은 K·V가 NaN이어도 무시한다. 어느 행에서든 보이는 K·V는 준비할 때,
  유효 토큰이 있는 행의 Q는 호출할 때 유한값인지 검사한다. 위반하면 예외를 낸다.
  입력뿐 아니라 내적과 정규화 전 누적값도 FP32 범위에서 표현할 수 있어야 한다.
  분모·최댓값·출력의 오버플로를 감지하면 결과를 폐기한다.
- [검증 함수](../src/split_attention.cpp)의 기준값은 분할하지 않고 FP64로 계산한다.
  두 경로는 누적 순서와 반올림이 달라질 수 있다. [회귀 시험](../tests/split_attention_test.cpp)은
  마스크, 인과 순서, GQA, 배치, 큰 점수, 빈 구간, 타일 경계, 예산 거부 및 입력 변경을 검사한다.
  [측정 도구](../tests/split_attention_bench.cpp)는 예열을 포함한 매 호출에서 모든 출력의
  절대 오차가 `5e-5 + 2e-4 × |기준값|` 이내인지 확인한다.

[GPU 구현](../src/split_attention_gpu.cpp)은 AXON의 cuBLAS GEMV 계획으로 점수를 만든다.
[기존 행 커널](../src/cuda_ops.cu) 중 `stats32`가 실제 `[m,l]`을 결과 버퍼에 쓴다.
장치 안에서 m만 별도 버퍼의 첫 칸에 복사하고 두 번째 칸은 1로 유지한다.
`weighted32`에 이 `[m,1]`을 전달해 정규화 전 타일별 가중합을 구하고
`finish32`로 합친다. 한 스트림에서 행마다 작업 공간을 재사용한다.
CPU는 GPU에서 받은 요약과 자신의 요약을 병합한다.

## 사용법

```cpp
#include <axon/split_attention.hpp>
using namespace axon::experimental;

AttentionShape shape{.tokens = 8192, .width = 64};
AttentionPlacement placement{.host_tokens = 4096,
                             .tail = AttentionPlacement::Tail::resident};
std::vector<float> k(8192 * 64), v(8192 * 64), q(64), output(64);
SplitAttention plan(shape, placement, k, v);
auto timing = plan.run(q, output, SplitAttention::Schedule::concurrent);
```

배열은 연속된 행 우선 FP32다. Q와 출력은 `[B,Hq,Q,d]`, K·V는 `[B,Hkv,T,d]`,
선택 마스크는 `[B,Hq,Q,T]`의 1바이트 정수다. `Hq`는 `Hkv`의 배수이고 연속된
`Hq/Hkv`개 쿼리 헤드가 KV 헤드 하나를 공유한다. `T=0`도 허용한다.
계획은 고정 입력을 복사하므로 준비 후 원본 K·V와 마스크를 해제할 수 있다.
같은 인스턴스의 중복 실행은 거절한다. 실행이 끝나야 결과가 유효하다.
CUDA 실패 시 다른 경로로 재시도하지 않는다. 완료를 확인할 수 없는 내부 메모리는
격리한다. 해당 계획과 출력을 폐기한다.

`SplitAttention::storage`는 할당 전에 입력 크기와 예산을 검사한다. 기본 한도는
계획당 256 MiB로, 일반 호스트 저장소와 최고 고정 호스트 저장소, 장치 저장소의
합에 적용한다. cuBLAS에 제공하는 4 MiB 작업 공간을 포함한다.
호출자 배열, 여러 계획의 합, 검증용 FP64 메모리, 페이지 반올림, 할당기 및
드라이버·라이브러리 내부 비용은 별도다.

## 재현

```bash
cmake -S . -B build-attn -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_HETEROGENEOUS=ON \
  -DAXON_WITH_CUDA=ON -DAXON_WITH_CUDA_OPS=ON
cmake --build build-attn --target axon_split_attention_test axon_split_attention_bench
build-attn/axon_split_attention_test --gpu
for session in 1 2 3; do
  build-attn/axon_split_attention_bench --gpu --session "$session" --samples 40 \
    > "attention-${session}.jsonl"
done
```

CPU 전용 빌드에서는 두 CUDA 옵션을 끄고 시험의 `--gpu`를 생략한다.
측정은 `--cpu`로 실행한다. GPU 경로가 없는 빌드에서 `--gpu`를 요청하면 실패한다.
GPU 빌드 조건은 [CUDA 엔진 문서](cuda-engine.ko.md)를 참조한다.

단일 배치·단일 헤드·쿼리 하나·폭 64에서 128, 1,024, 8,192, 32,768개 토큰을
시험한다. 매 세션의 시드로 입력과 크기 순서 및 계획 준비 순서를 정한다.
한 크기 안에서 K·V를 고정하고, 매 회차 동일한 새 Q를 모든 방식에 적용하며
실행 순서를 섞는다. 예열은 방식별 4회, 기본 측정은 40회다.

| 방식 | KV 배치 및 호출 순서 |
|---|---|
| `cpu_only` | 전부 CPU에 두고 한 구간으로 계산 |
| `cpu_split` | CPU 전용 대조군. 절반씩 따로 계산한 후 병합 |
| `gpu_resident` | 전부 GPU에 두고 매회 GPU에서 전체 요약 계산 |
| `gpu_streaming` | 고정 호스트 메모리에 준비된 KV 전량을 매회 GPU에 복사한 뒤 계산 |
| `split_sequential` | GPU 절반의 결과를 기다린 뒤 CPU 절반 계산 |
| `split_concurrent` | GPU 절반을 제출한 뒤 CPU 절반을 계산하고 GPU 완료 대기 |

GPU 실행에서는 `cpu_split`을 제외한 5개 방식을 비교한다.
동일한 `session, tokens, sample`로 짝을 맞춘다. `order`는 회차 안의 실행 순서다.
분할 순차·동시 비교는 동일한 계획을 공유한다. `prepare_ns`는 계획당 한 번의
생성 비용이며 각 행에 반복 표기한다. `prepare_order`로 최초 CUDA 초기화 가능성을
구분한다. `first_call_ns`는 방식별 첫 예열의 벽시계 시간이다.

`elapsed_ns`는 준비된 계획의 호출부터 호스트 결과 반환까지다. 입력 생성, FP64
검산 및 JSON 출력은 제외한다. `cpu_ns`, `submit_ns`, `wait_ns`, `merge_ns`는
각각 CPU 부분 계산, GPU 제출, 완료 확인, 병합·정규화에 든 벽시계 시간이다.
`gpu_ns`는 H2D 직전부터 D2H 직후까지 같은 CUDA 스트림의 두 이벤트 사이 시간이다.
제출 중 빈 구간도 포함할 수 있고 다른 구간과 겹친다. 이 수치를 벽시계 시간에
더하거나 커널과 CPU의 실제 중첩 시간으로 해석하지 않는다.

`prepare_h2d_bytes`는 초기 KV와 마스크 업로드, `h2d_bytes`와 `d2h_bytes`는
호출당 명시적 복사량이다. 폭 64일 때 상주·분할 방식은 Q 256바이트를 보내고
요약 264바이트를 받는다. 스트리밍은 여기에 토큰당 512바이트를 추가로 보낸다.
이 값은 버스 계측과 구별한다. 합성 입력 및 고정 절반 분할의 결과만으로
다른 KV 배치나 모델 전체의 성능을 추론하지 않는다.
