# CPU·CUDA 커널을 비교하고 채택하는 방법

작은 행렬이나 짧은 행에서는 준비 시간과 결과 복사가 실행 시간의 상당 부분을 차지할 수 있다. 한 번만 사용할 모델은 준비 비용까지 포함한다. 반복 요청은 준비와 첫 호출을 분리하고 동일한 입력과 도착 시각으로 비교한다. 선택된 후보와 기각 사유는 세션의 `explain`에서 확인한다.

## 어떤 변경이 적용되는가

| 대상 | 적용 범위 | 안전장치 |
|---|---|---|
| AVX2·FMA FP32 행렬·벡터 곱 | `RuntimeOptions::tune_kernels`로 기존 자동 바인딩이 선택한 일부 GEMV에 `gemv_pairs_avx2_fma`를 추가한다. 두 행이 가중치 로드를 공유하고 각 행이 누산기 4개를 쓴다. | M≥2, N=1, B 행 간격 1, K≥33, K를 32로 나눈 나머지가 0 또는 1이다. K=64·256과 정렬에 따라 계산 순서가 달라질 수 있는 K≥512, lda가 8의 배수인 조합을 제외한다. 기존 4개 합산 순서와 홀수 행 처리를 유지한다. |
| 짧은 x86 벡터·ARM | 짧은 행 끝의 16바이트 로드와 NEON FFT 상수 생성을 수정했다. | 페이지 경계, CPU 기능이 다른 환경과 교차 빌드를 검사한다. 에뮬레이터 시간은 장치 성능 판정에 쓰지 않는다. |
| CUDA FP32 | 명시적으로 `specialized_rows`를 사용하면 기본 후보와 특수 커널을 비교할 수 있다. | 기본 꺼짐. 형상, 자료형, 중간값 수명과 커널 실행 조건에 따라 일반 경로도 남겨 둔다. |
| DB 입력과 출력 | `SnapshotWindow`는 연속으로 일치하는 행을 묶어 복사한다. 비동기 추론 출력은 인코더가 사용하는 동안 `ResultLease`가 소유한다. | 오류·취소 시 슬롯을 회수하고 동기 호출의 소유권을 유지한다. DB 전송, 변환과 결과 쓰기에는 별도의 복사가 남는다. |
| PostgreSQL | 이진 int4·int8 등 고정 폭 필드의 로드·바이트 순서 변환 실험은 `-DAXON_WITH_POSTGRESQL=ON -DAXON_WITH_PG_BYTESWAP=ON`으로 빌드한다. | 기본 꺼짐. [격리된 DB 시험](../benchmarks/db/isa/README.md)에서 준비문 읽기 전체의 p99가 6개 조건 중 4개에서 악화됐다. |

### CUDA 후보 7개

- `subwarp_sum`, `subwarp_softmax`, `subwarp_layer_norm`은 열 1~8개를 8개 레인으로 처리한다. FP32 모멘트를 별도로 요청한 LayerNorm은 이 후보에서 제외한다.
- `bias_silu`는 뒤에 SiLU가 바로 이어지고 중간값을 더 사용하지 않는 bias 덧셈을 합친다.
- `repeat_rows_grid`는 원본 행렬이 128원소 이상일 때 타일 반복에 사용한다. `broadcast_add_rows`와 `broadcast_mul_rows`는 폭 32~1024를 다룬다. 복제 수는 최대 65,535이며 입력·출력 관계와 전체 크기를 검사한다. 합법적인 반복과 브로드캐스트 조합에서는 중간 배열 생성을 생략한다.

자세한 조건은 [행 배치](../src/cuda_row_layout.hpp), [연산 결합](../src/array_operators.inc), [세션 후보](../src/inference_candidates.cpp)에 있다. `Goal`에 필드가 추가됐으므로 기존 C++ 호출 프로그램은 새 헤더와 라이브러리로 함께 다시 빌드한다.

## 실행 예시

아래 예시는 추론과 CUDA 연산을 활성화한 빌드 디렉터리를 사용한다. 먼저 데이터 접근이 없는 합성 시험으로 설치와 커널명을 확인한다. GPU 단계는 사용할 권한이 있고 예약이 없는 유휴 장치 한 대에서만 실행한다. 전체 GPU UUID를 환경 변수로 지정한다.

```bash
python3 -B tests/inference_specialized.py build/axon_infer
export CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?set one full idle GPU UUID}"
export AXON_TEST_CUDA=1
build/axon_inference_cuda_test --specialized-only
python3 -B tests/inference_specialized.py build/axon_infer --cuda --pairs 4 --warmup 6 --repeats 64
python3 -B tests/inference_specialized.py build/axon_infer --cuda --pairs 4 --warmup 6 --repeats 64 --chained
```

실제 모델의 `pair.f32`에는 **서로 다른 유효한 FP32 입력 두 개**를 같은 형상으로 연이어 쓴다. 첫째 줄의 모드는 강제로 특정 커널을 고르지 않는다. CPU도 후보에 들어갈 수 있다. 직접 지정하는 저수준 `axon_infer --specialized-rows`는 기기 비교와 별개다.

```bash
for mode in qualify auto; do
  build/axon_infer_session model.axir input.f32 "result-$mode.f32" \
    --mode latency --profiling "$mode" --profiles ./profiles \
    --cuda-idle --specialized-rows --canaries pair.f32 \
    --period-us 10000 --deadline-us 50000 --samples 12 --warmup 3 --repeats 3
done
```

C++에서는 [`Goal::specialized_rows`와 `Session::prepare_family`](../include/axon/inference_session.hpp)를 사용한다. 이 옵션은 명시적 CUDA 허용, 유휴 장치 확인, 고정 도착, qualify 또는 auto가 필요하다. 배경 전송·필수 SM 분할과 함께 지정하면 거절한다. GPU가 비었는지 판단할 수 없는 경우에도 이 옵션을 허용하지 않는다. 커널에 맞는 연산이 없으면 후보 제외 사유를 확인한다.

두 입력을 제공한 고정 주기 검증은 예정 순번에 따라 입력과 참조값을 교대하고 다음 회차에서 시작 순서를 바꾼다. 요청이 거절돼도 다음 입력의 순번을 당기지 않는다. `canary_submitted`는 두 입력의 실제 제출 건수다. 이전 교대 규칙과 다른 프로파일 키를 사용한다. `qualified`, `cache`, `selected`와 각 검증 창의 실제 제출·완료·마감 실패를 함께 확인한다. 예시 12건은 동작 점검 규모다. p99.9나 최악 실행 시간의 보장 근거로 사용할 수 없다.

## 재현과 판정

[합성 시험기](../tests/inference_specialized.py)는 bias, 반복, 브로드캐스트, 폭 6, 혼합 그래프를 생성한다. 입력과 실행 순서를 바꾸고 CPU 참조와 CUDA 결과, 실제 선택된 커널을 대조한다. 단독 실행과 CUDA Graph 재생을 분리한다. 합성 체크섬 검증은 모델의 전체 출력 검증을 대체할 수 없다. [커널 단위 시험](../tests/inference_cuda_test.cpp)과 함께 실행한다.

환경이 바뀌면 CPU 스레드, 장치, 드라이버, 빌드, 경쟁 부하, 주기, 전송량을 고정해 다시 평가한다. 배경 처리량과 마감 실패까지 포함하는 시험은 [고정 도착 실험](../benchmarks/inference/latency.md)을 사용한다. 유휴 여부 확인은 예약을 획득하지 않는다. 커널별 손익은 기기마다 달라 모든 장치에 일괄 적용하지 않는다.
