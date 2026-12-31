# 같은 AXIR을 CPU와 CUDA에서 반복 실행하기

`Session`은 모델과 장치에 맞는 후보를 준비한 뒤 결과와 지연을 비교한다. 특정 구현을 대조할 때는 `Engine` 또는 `axon_infer`에 경로를 직접 지정한다. [재현 조건과 측정표](../benchmarks/inference/optimized.ko.md)에는 고정 경로와 자동 선택 결과를 구분해 기록했다.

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

s = axon.prepare("demo.axir", cpu_threads=2, expected_calls=4096)
print(json.loads(s.explain())["selected"])
x = s.input_buffer()
x.fill(0.25)
y = s.run()
print(float(y.sum(dtype=np.float64)))

# 앱이 소유하는 배열에 직접 쓰려면 한 번만 바인딩한다.
source = np.ones_like(x)
target = np.empty_like(y)
s.bind(source, target)
assert s.run() is target
saved = s.run(source).copy()
```

- `run(x)`는 이번 호출에만 입력을 바꾼다. 다음 실행이 같은 출력 배열을 덮어쓰므로 이전 결과를 보관할 때 복사한다. 입출력은 겹치지 않는 C 연속, 네이티브 바이트 순서의 정렬된 2차원 FP32 NumPy 배열이어야 한다. 출력은 쓰기 가능해야 한다.
- 준비와 동기 실행은 GIL을 해제한다. 실행 중 다른 스레드가 버퍼를 수정하거나 크기를 바꾸면 안 된다. 준비한 스레드와 프로세스에서만 사용한다. `example`은 준비할 때 복사하는 대표 입력이다. 실제 입력은 별도로 채운다.
- `latency_ns`, `mode="latency"` 또는 `"throughput"`, `expected_calls`로 목표를 지정한다. `profiles`는 사용자 전용 디렉터리다. 기본 CPU wheel에는 CUDA 코드가 없다. CUDA 빌드에서 유휴 장치를 명시적으로 허용할 때만 `cuda_idle=True`를 쓴다. Python 동기 API는 마감 접수나 GPU 강제 지정 기능을 제공하지 않는다.

## 장치별 후보

[후보 구성](../src/inference_candidates.cpp)과 [선택 정책](../src/inference_planner.cpp)은 같은 `Session`을 사용한다. 새 후보를 제외하려면 `Goal::optimize=false`, `axon.prepare(..., optimize=False)` 또는 `axon_infer_session --no-optimize`를 사용한다. 이 옵션은 기존 CPU 융합이나 타일링을 끄지 않는다. 기존의 두 경로 승인 도구는 타일링과 신규 후보를 모두 제외한다.

| 직접 비교 옵션 | 적용 범위와 비용 |
|---|---|
| `--fuse-cpu --cpu-panel 16` | AVX2와 FMA, 최대 6행×16열. 상수 오른쪽 행렬을 K 순으로 재배열하고 L1 크기로 축약 구간을 계산한다. |
| `--fuse-cpu --cpu-panel 32` | AVX-512F 빌드와 지원 CPU, 최대 8행×32열. 행 꼬리와 마지막 K 구간을 따로 처리한다. |
| `--attention blocked` | AVX2, 폭 64, 토큰 1~128인 밀집 단일 헤드. 질의 네 개가 같은 K와 V를 읽는다. |
| `--device cuda:0 --single-wait --replay` | 고정 입출력에서 H2D, 계산 그래프, D2H를 같은 스트림에 순서대로 넣고 한 번 기다린다. 전송은 캡처 밖에 있다. `--replay`를 빼면 일반 체인과 비교할 수 있다. |
| `--fuse-mlp` | 재사용되지 않는 FP32 bias와 ReLU, 또는 잔차 덧셈과 폭 64의 affine LayerNorm 패턴을 결합한다. `--fuse-linear-bias`는 별도 cuBLASLt 후보로 비교한다. |
| `--device cuda:0 --attention batched` | 상주 K/V를 이용해 여러 질의를 함께 계산한다. 점수 행렬 작업 공간이 필요하다. |
| `--device cuda:0 --attention fused` | 폭 64와 토큰 1~128에서 밀집 연산을 융합한다. 두 CUDA Attention 후보 모두 CPU 접두 구간 없이 `--replay`와 조합할 수 있다. |

CPU 패널은 단일 곱의 결과 원래 행 수가 2 이상이고 열 수가 패널 폭의 배수인 상수 가중치에 적용한다. 자동 탐색은 입력 32행부터 시작한다. 표준/전치 방향을 구분해 패킹을 공유하고 추가 저장량을 arena 한도에 반영한다. 진단의 `packed_panel_bytes`와 `cpu_panel`을 함께 확인한다. 작은 배치에서는 준비 비용이나 캐시 사용량 때문에 이득을 잃을 수 있다.

기존 AXIR의 고정 단일 헤드 Attention 범위가 유지된다. 마스크·인과 경계가 필요한 일반 `SplitAttention`은 표준 경로를 사용한다. 유효 토큰의 점곱과 최대값 보정이 비유한 값이면 실행 오류로 보고한다. SM 분할, 배경 전송, 별도 큐와 Graph replay를 동시에 활성화하지 않는다. 지정한 필수 캡처를 만들지 못하면 실패한다.

## 프로파일과 수명

- `axon_infer_session model.axir --cpu-threads 4 --expected-calls 100000`으로 모델의 입력 형상을 사용해 합성 요청을 실행할 수 있다. 실제 입력과 출력을 지정하려면 모델 뒤에 `input.f32 output.f32`를 추가한다. 보고서의 `explain.candidates`, `selected`, `validation`에서 두 측정 구간과 선택 후 검증을 구분한다.
- 일반 latency 선택에서 후보의 두 구간 모두 p50과 p99가 악화되지 않고 준비비를 호출 수로 나눈 비용을 포함한 p99가 개선돼야 교체한다. 모델, 대표 입력, 장치, 실행 파일, Python 확장 등 추론 코드가 들어 있는 모듈, 수학 라이브러리, 실행 설정을 프로파일에 반영한다. [고정 도착 검증](inference-session.ko.md)은 별도 절차다.
- `OperatorChain::run_pinned`는 전체 쓰기가 게시된 AXON 소유 버퍼를 사용한다. 부분 쓰기 뒤에는 전체 쓰기를 다시 게시한다. 비동기 오류 후 완료 여부가 불명확하면 해당 컨텍스트와 버퍼를 격리한다. `run_from_pinned`와 `run_to_pinned`는 [TensorRT 앞뒤](../benchmarks/inference/trt_resident.md)에서 중간 왕복만 제거한다.
- [ReplicaService](../include/axon/inference_replicas.hpp)는 단일 제출자가 고정된 여러 워커에 명시적으로 분산하는 API다. 공유 `ResourcePool`과 슬롯 예산을 요구한다. 워커마다 엔진과 가중치, 임시 메모리, 결과 수명이 독립적이고 워커 간 완료 순서가 달라질 수 있다. `try_submit`으로 받은 티켓은 취소·종료 후에도 `try_take`로 회수한다. 결과를 오래 보유하면 새 접수가 거절될 수 있다. [사용과 오류 시험](../tests/inference_replicas_test.cpp)을 참고한다. Session의 자동 후보, Graph replay, 주기 검증에 연결하지 않았다.
- 이 측정은 지연 상한을 증명하지 않는다. GPU 사용 권한과 외부 예약 확인이 먼저다. SM 분할로 메모리 대역폭, 복사 엔진이나 다른 프로세스의 실행을 독점할 수 없다.
