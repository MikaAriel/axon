# GPU 상주 연산의 실측 프로파일

프로파일을 한 번 지정하면 AXON은 계획 준비 시 해당 GPU에서 검증한 커널을 고른다. 입력, 출력과 작업 공간은 계획을 반복 실행하는 동안 재사용한다. 실행 중에 후보를 탐색하거나 프로파일을 다시 읽지 않는다.

```python
import axon
import numpy as np

rt = axon.Runtime(gpu_profile="execution.json")
gpu = rt.cuda
x = gpu.upload(np.ones((1024, 1024), dtype=np.float32))
out = gpu.empty((1024, 1024), np.float32)
plan = rt.prepare_transpose(x, out=out, expected_calls=1000)
print(rt.gpu_profile_status, rt.last_selection)
for _ in range(1000):
    plan.execute()
result = out.to_host()
```

`expected_calls`는 같은 계획의 예상 사용 횟수다. 실제 반복은 호출자가 제어한다. 값만 바꿀 때는 같은 장치 배열에 `x.copy_from(new_x)`로 덮어쓴다. `plan.execute()`의 결과는 다음 실행에 재사용되는 장치 버퍼다. 보관할 결과만 별도로 복사한다.

| Python API | 입력과 출력 | 프로파일 후보 |
|---|---|---|
| `rt.prepare_masked_pool(scores, mask, values, expected_calls=1000)` | 점수·마스크 (M,K), 값 (M×K,N), 출력 (M,N) | 128개씩 부분합 또는 64·128·256개씩 정규화와 부분합을 융합 |
| `rt.prepare_transpose(a, expected_calls=1000)` | (M,K) → (K,M) | 공유 메모리 32×33 타일, 32×8 스레드 |
| `rt.prepare_matmul(a, b, expected_calls=1000)` | (M,K) × (K,N) → (M,N) | N > 1일 때 cuBLASLt, N = 1일 때 L2 접근 정책 |

네이티브 FP32 또는 FP64 장치 배열을 같은 `rt.cuda`에서 만든다. 세 함수 모두 출력 재사용을 위한 `out=`을 받는다. 마스크는 점수와 같은 자료형을 쓰고, 전부 가려진 행의 출력은 0이다. 가중합의 자동 선택은 측정한 `scale=1.0`으로 한정한다. 이 정책은 NumPy 호스트 배열, 체인 그래프, 실시간 실행 또는 마감 시간이 있는 계획에 적용하지 않는다.

## 로컬 프로파일 만들기

Linux에서 CUDA 드라이버와 cuBLAS, cuFFT, NVRTC, Python 개발 파일과 NumPy가 필요하다. 별도 SDK 경로는 기존 CUDA 빌드 옵션으로 지정한다. GPU 한 장을 선택하고 부하가 일정한 상태에서 실행한다. 매번 새 디렉터리를 사용한다.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_PYTHON=ON \
  -DAXON_WITH_CUDA=ON -DAXON_WITH_CUDA_OPS=ON
cmake --build build --parallel 4 --target axon_python axon_runtime_c
export PYTHONPATH="$PWD/build"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
tool=tools/benchmark_gpu_policy.py
python3 "$tool" measure --tune tune.jsonl --raw screen.gz > screen.json
python3 "$tool" verify screen.json screen.gz
python3 "$tool" confirm screen.json --raw confirm.gz > confirmed.json
python3 "$tool" verify confirmed.json screen.gz confirm.gz
python3 "$tool" report confirmed.json > report.csv
python3 "$tool" export confirmed.json screen.gz confirm.gz > execution.json
python3 "$tool" export confirmed.json screen.gz confirm.gz --check execution.json
python3 "$tool" replay execution.json --source confirmed.json > replay.json
python3 "$tool" audit execution.json confirmed.json --raw audit.gz > audit.json
python3 "$tool" verify-audit execution.json audit.json audit.gz
```

- `--tune`은 별도 입력으로 마스크 가중합과 cuBLASLt 후보를 먼저 비교한다. GEMM의 기본 탐색은 작업 공간 0·1·4MiB, `--extended`는 16·32MiB도 포함한다. 알고리즘, 타일, 단계, 분할, 합산 방식, 내부 및 클러스터 형상, 정렬과 작업 공간을 대조한다. 설정이 달라지면 준비 단계에서 기존 경로로 돌아간다. 입력 정밀도와 계산 모드는 유지한다.
- `measure`는 두 입력 시드로 각 조건의 기준 경로와 후보를 비교한다. 기본값은 경로당 1,000회씩 6쌍이다. 실행 순서는 두 방향을 같은 수로 무작위 배치하고 쌍마다 입력을 갱신한다. `--samples 1`, `10`, `100`은 진단용이다. 측정 자료를 생성해도 실행 정책은 바뀌지 않는다.
- 각 시드에서 총시간이 6쌍 중 5쌍 이상 짧고, 총시간 중앙값이 10% 이상 줄고, p99 중앙값 증가율이 5% 이하이며, 1ms 초과 횟수가 늘지 않아야 한다. 출력 일치와 후보 커널 실행도 필수다.
- `confirm`은 통과한 조건만 새 입력으로 다시 비교한다. 매 후보 계획의 준비 시간에 Python API 호출과 선별 프로파일 읽기·검증을 포함한다. 모든 시드에서 통과한 조건만 남긴다. 선별 후보가 하나도 없으면 확인 단계를 중단하며 기본 경로를 계속 쓰면 된다.
- `verify`는 GPU 없이 압축 원자료의 순서·호출 수·개별 시간과 요약값을 대조한다. `replay`는 별도 입력으로 실제 GPU의 선택과 결과를 검증한다. 각각 일치하는 호출 수와 미등록 호출 수 999로 한 번씩 실행한다.
- `export`는 측정 기록과 원자료로 실행 규칙을 다시 계산한다. `execution.json`에는 선택표와 원본 지문, 환경과 적용 범위가 남는다. 원본 파일도 직접 지정할 수 있다.
- `audit`는 실행 파일을 고정하고 별도 시드로 양쪽 모두 공개 API를 사용해 측정한다. 계획마다 파일 읽기와 환경 검사를 포함하며 프로세스의 경량 파일 해석 캐시는 예열된다. `verify-audit`의 `passed`가 `tested`보다 작으면 파일 전체를 설치하지 않는다. 명시 로컬 파일은 감사 탈락 항목도 그대로 담으므로 진단용으로만 사용한다.
- `report`의 `passed`는 해당 시드의 판정이고 `selected`는 전체 교집합이다. `rejected_by`에서 승수, 총시간, p99, 1ms 초과 등 탈락 이유를 확인한다.

## 저장과 적용 범위

파일 위치는 호출자가 지정한다. 예를 들어 `~/.local/share/axon/gpu/<장치별 디렉터리>/<측정일>/`에 JSON과 원자료를 함께 보관한다. 저장소의 [측정 기록](../benchmarks/gpu-optimization-20261227/README.md)은 재검증용이다. 같은 모델명만으로 다른 GPU에 적용할 수 없다.

`Runtime(gpu_profile=...)`은 현재 부팅에서 만든 로컬 파일 또는 검토된 파일을 허용한다. 첫 준비 시 장치 식별값, 아키텍처, 드라이버와 빌드, 라이브러리, L2 설정과 관련 환경을 확인한다. 키는 연산, 정밀도, 세 차원과 예상 호출 수까지 일치해야 한다. 장치가 다르거나 로컬 파일의 부팅이 다르면 기본 경로를 사용한다. 직접 지정한 파일이 손상되면 예외를 발생시킨다. 파일을 교체한 뒤 `rt.clear_cache()`를 호출하면 다음 준비에서 다시 읽는다. 이미 만든 계획은 유지된다.

자동 검색용 파일은 [독립 부팅 수집·검토·설치 절차](gpu-admission.ko.md)로 만든다. 위의 단일 부팅 명령은 로컬 비교와 이전 측정 기록 재검증용이다. 자동 설치에는 동일한 GPU에서 각각 다른 부팅으로 수집한 세 묶음 이상과 최종 실행표의 독립 재생·감사 자료가 필요하다.

기본 `axon.Runtime()`은 첫 CUDA 상주 계획을 준비할 때 파일을 찾는다. 직접 지정한 `gpu_profile`, 환경 변수 `AXON_GPU_PROFILE`의 파일, `AXON_GPU_PROFILE_DIR`의 장치별 파일 순으로 경로를 결정한다. 디렉터리의 기본값은 Python 모듈 옆 `axon-gpu-policies`다. 자동 검색과 환경 변수는 실행표와 검증 기록이 결합된 설치 파일만 허용한다. 실행표만 복사하면 기본 경로를 사용한다. 미일치 시 기본 커널을 사용하며 다른 파일을 연속해서 시도하지 않는다. `profile="off"`는 검색을 끈다. 파일 지문은 일관성 검사용이다. 신뢰할 수 있는 경로에만 설치한다.

프로세스의 경량 파일 해석 캐시는 최대 512KiB인 파일 8개까지 내용 기준으로 유지한다. GPU 포인터나 계획은 이 캐시에 들어가지 않는다. 16MiB를 초과하는 정책 파일은 읽지 않는다.

## 입력이 바뀌는 배치

일반 NumPy 배열 64개에 같은 가중치 B를 곱해 모든 출력을 호스트에서 소비하는 예다. 입력은 연속된 FP32 배열이며 형상은 `(batch, M, K)`, B는 `(K, N)`, 출력은 `(batch, M, N)`이다.

```python
import axon
import numpy as np

rt = axon.Runtime()
b = np.eye(128, dtype=np.float32)
x = np.ones((64, 128, 128), dtype=np.float32)
out = np.empty_like(x)
pipeline = rt.prepare_gemm_pipeline(128, b, slots=2, budget_bytes=32 << 20)
pipeline.execute(x, out=out)
np.testing.assert_array_equal(out, x)

x.fill(2)
ticket = pipeline.submit(x, out=out)
# 여기서 입력 x를 갱신하거나 다른 CPU 작업을 진행할 수 있다.
result = ticket.wait()
print(pipeline.diagnostics())
```

- 가중치는 준비 시 복사한다. B를 바꾸면 계획을 다시 만든다. `slots=1`은 직렬, `slots=2`는 전송과 계산을 겹칠 수 있는 고정 버퍼다. 동기식 `execute`는 호출이 끝날 때까지 입력과 출력을 점유한다.
- `submit`은 배치 입력을 복사한 뒤 별도 작업자에서 실행한다. `ticket.done()`은 작업자 상태다. `wait()`에서 오류를 확인하고 전체 결과를 한 번만 게시한다. 티켓을 버리면 완료를 기다린 후 결과를 폐기한다. 계획당 대기 중인 티켓은 하나이며 완료된 티켓도 해제하기 전까지 계획을 참조한다. 실행 중인 배열을 강제로 재할당하지 않는다.
- 비동기는 입력과 출력 전체 크기만큼 추가 호스트 공간이 필요하다. 한 번 확보한 공간은 재사용한다. `reserved_budget_bytes`는 계획이 확보한 공간, `async_bytes`는 그중 비동기 공간이다. 사용자 배열과 CUDA 라이브러리 내부 할당은 별도다. 예산을 넘으면 준비 또는 제출 시 실패한다. 제출 후 실패한 연산은 자동으로 다시 실행하지 않는다.
- 같은 GPU 입력과 출력으로 반복할 때는 장치 계획의 `execute_many(count)`가 Python 호출을 한 번으로 줄인다. 각 실행은 동기식이며 마지막 출력만 유효하다. 입력이 달라지는 일괄 처리에는 위 파이프라인을 쓴다.
- CUDA 체인과 재생 그래프는 같은 슬롯에서 차례로 실행하는 노드의 작업 공간을 공유한다. 공간은 각 슬롯에서 가장 큰 요청에 맞추고 동시 사용 슬롯은 분리한다. 중간 배열은 이전 사용이 끝나고 저장 공간의 형식과 용량이 맞을 때 다른 형상으로도 재사용한다. `shared_workspace_per_slot`과 `intermediate_reshapes`에서 확인할 수 있다.

## 진단 도구

```bash
python3 tools/benchmark_gpu_reuse.py execution.json --limit 2 > reuse.json
python3 tools/benchmark_gpu_batch.py --shape 256 256 256 --blocks 8 > batch.json
python3 tools/benchmark_gpu_host.py --size 256 > host.json
python3 tools/trace_gpu_plan.py --probe --op masked_pool --variant fused128
```

호출 횟수 도구의 손익분기점은 추가 측정 지점을 고르는 데 쓴다. 1·10·100회의 짧은 측정으로 미등록 호출 수를 승인하지 않는다. 배치 도구는 준비·실행·해제 비용을 포함한다. 호스트 비교 도구는 이미 준비한 계획에 새 입력을 넣고 NumPy와 AXON이 호스트 결과를 완성하는 시간만 비교한다.

NVTX 3 헤더만 있는 환경에서는 다음과 같이 선택적 진단 모듈을 빌드할 수 있다. 프로파일러를 켠 실행의 시간은 선택표에 넣지 않는다.

```bash
c++ -O2 -shared -fPIC -I/usr/local/cuda/include tools/trace_gpu_nvtx.cpp -ldl -o nvtx.so
export AXON_TRACE_NVTX_LIBRARY="$PWD/nvtx.so"
python3 tools/trace_gpu_plan.py --probe --op masked_pool --variant fused128
```

## 선형 연산과 열별 bias

`X[M,K] @ W[N,K].T + bias[1,N]`의 출력은 `[M,N]`이다. 모든 배열은 동일한 CUDA 컨텍스트의 FP32 또는 FP64 장치 배열이어야 한다. 다음 예제는 입력을 장치에 유지하고 마지막 출력만 호스트로 옮긴다.

```python
import axon
import numpy as np

rt = axon.Runtime()
gpu = rt.cuda
x = gpu.upload(np.ones((37, 113), dtype=np.float32))
w = gpu.upload(np.ones((83, 113), dtype=np.float32))
bias = gpu.upload(np.ones((1, 83), dtype=np.float32))
linear = rt.prepare_linear(x, w, bias)
linear.execute()
np.testing.assert_array_equal(linear.out.to_host(), np.full((37, 83), 114, dtype=np.float32))
```

단일 소비자가 읽는 가중치 전치는 행렬곱의 전치 속성으로 처리한다. 중간 곱의 결과를 입력 정밀도로 반올림한 뒤 bias를 더하는 것이 기본이다. `fuse_bias=True`는 중간 반올림이 달라질 수 있는 cuBLASLt 융합을 허용한다. 지원되지 않는 조합은 분리 계산으로 실행한다. 실제 선택은 `rt.last_selection`과 `linear.diagnostics()`의 `removed_transposes`, `fused_biases`, `linear_algorithms`에서 확인한다. 일반 행렬곱의 선택표를 이 연산에 적용하지 않는다.

## 비동기 전송 메모리 사전 준비

```python
b = np.eye(256, dtype=np.float32)
x = np.ones((64, 256, 256), dtype=np.float32)
out = np.empty_like(x)
plan = rt.prepare_gemm_pipeline(256, b, async_capacity=len(x),
                                budget_bytes=40 << 20, pinned_budget_bytes=34 << 20)
ticket = plan.submit(x, out)
x.fill(2)
ticket.wait()
np.testing.assert_array_equal(out, np.ones_like(x))
```

`async_capacity`의 기본값은 0이다. 이때 첫 제출 시 일반 메모리와 작업자를 준비한다. 고정 배치 크기를 알면 준비할 때 지정하거나 유휴 상태에서 `plan.reserve_async(batch)`를 호출한다. 더 큰 배치를 제출하면 전체 한도 안에서 일반 메모리로 증설한다. 새 크기를 계속 사용할 경우 미리 다시 예약할 수 있다. 한도는 계획별 AXON 버퍼의 바이트 수다. 드라이버 내부 비용과 프로세스 전체 물리 메모리 여유는 별도로 관리한다.

FP32 한 쌍의 입력·출력 크기를 `F = 4 × M × (K+N)`, 가중치 크기를 `B = 4 × K × N`이라 한다. 슬롯 수가 S, 예약 개수가 Q이면 전체 예산으로 `4MiB + 2B + (2S+Q)F`를 확보한다. 고정 호스트 메모리는 준비 중 B 업로드를 포함해 `SF + max(B,QF)`까지 필요하다. 위 예제는 각각 38.5MiB와 33MiB다.

필수 슬롯과 B 준비 공간이 고정 한도를 초과하거나 전체 예산을 넘으면 `MemoryError`가 발생한다. 추가 고정 영역만 부족하면 일반 공간과 고정 슬롯을 함께 쓴다. 실행 중 CUDA 오류가 발생한 계획은 재사용하지 않는다. `diagnostics()`의 `transfer`, `fallback`, `async_pinned_bytes`, `allocations`, `host_copy_bytes`, `host_waits`로 실제 동작을 확인한다. [배치 측정 방법](gpu-followup.ko.md#재현-명령)과 [전송 추적](gpu-tracing.ko.md)을 참고한다.
