# 같은 AXIR을 CPU와 CUDA에서 반복 실행하기

`Session`은 모델과 장치에 맞는 후보를 준비한 뒤 결과와 지연을 비교한다. 특정 구현을 대조할 때는 `Engine` 또는 `axon_infer`에 경로를 직접 지정한다. [기존 재현 조건과 측정표](../benchmarks/inference/optimized.ko.md)와 [후속 커널 비교](../benchmarks/inference/kernel-followup.ko.md)에서 고정 경로와 자동 선택 결과를 확인할 수 있다.

## Python 애플리케이션

Linux에서 C++23 컴파일러와 OpenSSL 개발 파일이 필요하다. 기본 CPU wheel의 의존성을 유지하기 위해 모델 추론은 빌드할 때 켠다. CMake에서는 `AXON_WITH_INFERENCE`와 `AXON_WITH_PYTHON`을 함께 켠다.

```sh
python -m pip install . -Ccmake.define.AXON_WITH_INFERENCE=ON
```

[README의 변환 예제](../README.md#axon-inference)로 만든 `demo.axir`을 열어 입력과 출력을 재사용한다.

```python
import json
import numpy as np
import axon

# 짧은 작업은 CPU 경로를 직접 선택한다.
fixed = axon.load_cpu("demo.axir", fuse=False)
x = fixed.input_buffer()
x.fill(0.25)
y = fixed.run()
print(float(y.sum(dtype=np.float64)))

# CPU 융합을 요청하고 앱의 배열을 바인딩한다.
fused = axon.load_cpu("demo.axir", fuse=True)
print(json.loads(fused.explain())["parity_probes"])
source = np.ones_like(x)
target = np.empty_like(y)
fused.bind(input=source, output=target)
assert fused.run() is target
saved = target.copy()

# 반복 실행할 때는 실제 입력 예시로 후보를 측정한다.
s = axon.prepare("demo.axir", example=source, cpu_threads=2, expected_calls=4096)
print(json.loads(s.explain())["selected"])
s.bind(source, target)
assert s.run() is target
```

- `load_cpu(model, *, fuse=False)`는 CPU `Engine`을 직접 연다. CUDA 초기화, 후보 시간 측정, 프로파일 읽기·쓰기를 생략한다. 추가 인자는 키워드로 지정하는 불리언 `fuse`만 받는다. `True`는 적용 가능한 CPU 융합을 요청하고 두 입력으로 기본 경로와 결과를 대조한다. 단독 Attention은 `fuse=False`만 허용하고 두 입력을 FP64 기준 구현과 대조한다. 이 검사는 속도 개선을 확인하지 않는다. `explain()`은 엔진 진단 JSON을 반환한다.
- 두 API 모두 `axon.InferenceSession`을 반환한다. 기본 입출력 버퍼는 0으로 초기화한다. `bind`는 인자로 받은 배열을 참조하고 자기 자신을 반환한다. `run(x)`는 이번 호출에만 입력을 바꾼다. 다음 실행이 같은 출력 배열을 덮어쓰므로 이전 결과를 보관할 때 복사한다. 모델 형상과 정확히 일치하는 일반 `numpy.ndarray`를 사용한다. 입출력은 겹치지 않는 C 연속, 네이티브 바이트 순서의 정렬된 2차원 FP32 배열이어야 한다. 출력은 쓰기 가능해야 한다.
- 준비와 동기 실행은 GIL을 해제한다. 실행 중 다른 스레드가 버퍼를 수정하거나 크기를 바꾸면 안 된다. 준비한 스레드와 프로세스에서만 사용한다. `example`은 준비할 때 복사하는 대표 입력이다. 실제 입력은 별도로 채운다.
- `latency_ns`, `mode="latency"` 또는 `"throughput"`, `expected_calls`로 목표를 지정한다. `profiles`는 사용자 전용 디렉터리다. 기본 CPU wheel에는 CUDA 코드가 없다. CUDA 빌드에서 유휴 장치를 명시적으로 허용할 때만 `cuda_idle=True`를 쓴다. Python 동기 API는 마감 접수나 GPU 강제 지정 기능을 제공하지 않는다.

## 장치별 후보

[후보 구성](../src/inference_candidates.cpp)과 [선택 정책](../src/inference_planner.cpp)은 같은 `Session`을 사용한다. 새 후보를 제외하려면 `Goal::optimize=false`, `axon.prepare(..., optimize=False)` 또는 `axon_infer_session --no-optimize`를 사용한다. 이 옵션은 기존 CPU 융합이나 타일링을 끄지 않는다. 기존의 두 경로 승인 도구는 타일링과 신규 후보를 모두 제외한다.

| 직접 비교 옵션 | 적용 범위와 비용 |
|---|---|
| `--fuse-cpu --cpu-panel 16` | AVX2와 FMA, 최대 6행×16열. 상수 오른쪽 행렬을 K 순으로 재배열하고 L1 크기로 축약 구간을 계산한다. |
| `--fuse-cpu --cpu-panel 32` | AVX-512F 빌드와 지원 CPU, 최대 8행×32열. 행 꼬리와 마지막 K 구간을 따로 처리한다. |
| `--fuse-cpu --cpu-panel 64` | AVX-512F와 FMA, 최대 6행×64열. 출력 64열을 네 벡터로 나눠 누적한다. |
| `--attention blocked` | AVX2, 폭 64, 토큰 1~128인 밀집 단일 헤드. 질의 네 개가 같은 K와 V를 읽는다. |
| `--attention vectorized` | AVX-512F와 FMA, 폭 64, 토큰 1~128. K를 16토큰 단위로 재배열해 질의를 최대 네 개씩 처리한다. |
| `--device cuda:0 --single-wait --replay` | 고정 입출력에서 H2D, 계산 그래프, D2H를 같은 스트림에 순서대로 넣고 한 번 기다린다. 전송은 캡처 밖에 있다. `--replay`를 빼면 일반 체인과 비교할 수 있다. |
| `--fuse-mlp` | 재사용되지 않는 FP32 bias와 ReLU, 또는 잔차 덧셈과 폭 64의 affine LayerNorm 패턴을 결합한다. `--fuse-linear-bias`는 별도 cuBLASLt 후보로 비교한다. |
| `--device cuda:0 --attention batched` | 상주 K/V를 이용해 여러 질의를 함께 계산한다. 점수 행렬 작업 공간이 필요하다. |
| `--device cuda:0 --attention fused` | 폭 64, 토큰 1~128. 256스레드 블록 하나가 질의 한 행을 처리한다. |
| `--device cuda:0 --attention warp` | 폭 64, 토큰 1~128. 업로드할 때 K를 한 번 재배열한다. 32스레드 워프 하나가 질의 한 행을 처리한다. |

CPU 패널은 배치가 하나인 X @ W 또는 X @ W.T의 상수 가중치에 적용한다. 모델 입력과 타일로 나누기 전 곱의 결과가 각각 2행 이상이어야 하고 곱의 출력 열 수가 패널 폭의 배수여야 한다. `--cpu-tile-rows 1`과 함께 쓸 수 없다. 모든 패널은 AVX2와 FMA를 요구한다. 32열·64열 패널과 `vectorized`는 `AXON_WITH_AVX512=ON` 빌드와 실행 CPU의 AVX-512F·FMA 지원이 필요하다. 표준/전치 방향을 구분해 패킹을 공유하고 추가 저장량을 arena 한도에 반영한다. 진단의 `packed_panel_bytes`와 `cpu_panel`을 함께 확인한다. 작은 배치에서는 준비 비용이나 캐시 사용량 때문에 이득을 잃을 수 있다.

### Attention 메모리와 그래프 범위

AXIR은 마스크 없이 고정된 K/V를 쓰는 단독 단일 헤드 Attention을 지원한다. 마스크·인과 경계가 필요한 일반 `SplitAttention`은 표준 경로를 사용한다. `--host-tokens`로 CPU에 일부 토큰을 배정하는 CUDA 실행도 표준 경로에서만 가능하다. 직접 지정한 장치·명령어 집합·형상이 후보와 맞지 않으면 준비를 거절한다.

질의 행 수 Q, K/V 토큰 수 T, P = 16 × ceil(T/16)일 때 다음 수량에 4를 곱하면 관리 버퍼의 바이트 수가 된다.

- `vectorized`의 호스트 메모리는 K/V, 결과, 점수 작업 공간을 합쳐 FP32 `64*(P+T) + 64*Q + 4*P`개다. 지수함수 근사와 합산 순서에 따라 반올림이 달라질 수 있다. 유효 토큰의 점곱과 최대값 보정이 비유한 값이면 실행 오류로 보고한다.
- `fused`와 `warp`의 장치 메모리와 준비 중 최대 고정 호스트 메모리는 각각 FP32 `2*64*(Q+T)`개다. 준비 후 고정 호스트 메모리는 `2*64*Q`개다. 드라이버·컨텍스트와 호출자 버퍼는 별도다. `batched`는 전체 점수 행렬과 연산 작업 공간이 더 필요하다.
- 세 CUDA 후보는 모두 K/V를 준비할 때 한 번 올린다. `--replay`는 워밍업 뒤 계산만 캡처한다. 매 호출에 Q 업로드와 결과 다운로드가 남는다. 지정한 필수 캡처를 만들지 못하면 실패한다. Attention은 `--single-wait`, `--profile-cuda`, CPU 융합, 격리 레인과 조합할 수 없다. SM 분할, 배경 전송, 별도 큐와 Graph replay를 동시에 활성화하지 않는다.

## 프로파일과 수명

- `Session`은 입력 32행부터 CPU 패널을, 질의 4행부터 짧은 CPU Attention 후보를 검토한다. 허용된 유휴 GPU에서는 조건에 맞는 상주 Attention의 일반 실행과 replay를 비교할 수 있다. 직접 지정한 `Engine`이나 `load_cpu`의 결과 대조만으로 자동 선택하지 않는다.
- `axon_infer_session model.axir --cpu-threads 4 --expected-calls 100000`으로 모델의 입력 형상을 사용해 합성 요청을 실행할 수 있다. 실제 입력과 출력을 지정하려면 모델 뒤에 `input.f32 output.f32`를 추가한다. 보고서의 `explain.candidates`, `selected`, `validation`에서 두 측정 구간과 선택 후 검증을 구분한다.
- 목표를 충족하는 후보를 우선한다. 목표 충족 여부가 같은 latency 후보끼리는 두 측정 구간 모두 마감 실패 수, p50, p99가 늘지 않아야 한다. 준비 시간을 예상 호출 수로 나눠 더한 뒤에도 p50이 악화되지 않고 p99가 개선돼야 교체한다. 모델, 대표 입력, 장치, 실행 파일, Python 확장 등 추론 코드가 들어 있는 모듈, 수학 라이브러리, 실행 설정을 프로파일에 반영한다. [고정 도착 검증](inference-session.ko.md)은 별도 절차다.
- `OperatorChain::run_pinned`는 전체 쓰기가 게시된 AXON 소유 버퍼를 사용한다. 부분 쓰기 뒤에는 전체 쓰기를 다시 게시한다. 비동기 오류 후 완료 여부가 불명확하면 해당 컨텍스트와 버퍼를 격리한다. `run_from_pinned`와 `run_to_pinned`는 [TensorRT 앞뒤](../benchmarks/inference/trt_resident.md)에서 중간 왕복만 제거한다.
- [ReplicaService](../include/axon/inference_replicas.hpp)는 단일 제출자가 고정된 여러 워커에 명시적으로 분산하는 API다. 공유 `ResourcePool`과 슬롯 예산을 요구한다. 워커마다 엔진과 가중치, 임시 메모리, 결과 수명이 독립적이고 워커 간 완료 순서가 달라질 수 있다. `try_submit`으로 받은 티켓은 취소·종료 후에도 `try_take`로 회수한다. 결과를 오래 보유하면 새 접수가 거절될 수 있다. [사용과 오류 시험](../tests/inference_replicas_test.cpp)을 참고한다. Session의 자동 후보, Graph replay, 주기 검증에 연결하지 않았다.
- 이 측정은 지연 상한을 증명하지 않는다. GPU 사용 권한과 외부 예약 확인이 먼저다. SM 분할로 메모리 대역폭, 복사 엔진이나 다른 프로세스의 실행을 독점할 수 없다.
