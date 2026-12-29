# TensorRT 10에서 AXON 배열 재사용하기

[공개 헤더](../include/axon/inference_tensorrt.hpp) · [구현](../src/inference_tensorrt.cpp) · [벤치마크](../tools/infer_trt.cpp) · [CPU와 AXIR](inference-cpu.ko.md)

`axon::inference::TensorRTSlot`은 신뢰하는 TensorRT 엔진 한 개에 고정된 입력과 출력, 실행 컨텍스트 한 개, CUDA 스트림 한 개를 연결한다. AXIR 변환이나 Python 없이 준비된 TensorRT 엔진을 실행한다. 기존 AXIR 로더와 `Session` 자동 후보에 영향을 주지 않는 선택 모듈이다.

## 지원 조건

- Linux 64비트에서 CUDA 연산과 TensorRT 10.4 이상 10.x를 사용한다. 런타임과 헤더의 주·부 버전이 일치해야 한다. 엔진의 실제 역직렬화 성공도 필요하다. [NVIDIA의 Volta 지원 범위](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.4.0.html)에 따라 SM70은 이 모듈에서 10.4만 허용한다.
- 장치 메모리의 정적 2차원 FP32 입력 하나와 출력 하나, 조밀한 행 우선 선형 형식, 최적화 프로파일 하나만 허용한다. 형상 텐서, 동적 형상, 벡터화 포맷, 보조 스트림, 스트리밍 가중치는 거절한다. 입출력 FP32만 검사하므로 내부 계산 정밀도는 엔진을 빌드할 때 별도로 고정한다.
- 최대 1 GiB인 신뢰된 로컬 엔진과 별도로 확보한 소문자 SHA-256이 필요하다. 출처가 불분명한 엔진은 로드하지 않는다. 파일을 한 번 읽어 해시를 확인한 바이트를 그대로 역직렬화한다.
- 할당이 허가된 유휴 GPU 한 장의 완전한 UUID가 필요하다. `load`는 기존 Session의 NVML 유휴·프로세스·메모리·드라이버·UUID 검사를 거친다. 조회 결과는 예약을 대신하지 않는다. 검사 실패 시 CPU로 전환하지 않는다.
- AXON 장치 메모리 예산의 기본값은 1 GiB, pinned 예산은 256 MiB다. 입력, 출력과 `getDeviceMemorySizeV2()`로 조회한 실행 메모리는 AXON 배열로 할당한다. TensorRT 런타임, 엔진 가중치, 드라이버 내부 메모리는 이 한도에 포함되지 않는다. 전체 VRAM은 별도로 관측해야 한다.

## 빌드

```sh
cmake -S . -B build-trt -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=OFF -DAXON_WITH_OPENBLAS=OFF \
  -DAXON_WITH_ONEMKL=OFF -DAXON_WITH_INFERENCE=ON -DAXON_WITH_CUDA=ON \
  -DAXON_WITH_CUDA_OPS=ON -DAXON_WITH_TENSORRT=ON \
  -DAXON_CUDA_ROOT="$CUDA_HOME" -DAXON_TENSORRT_ROOT="$TRT_ROOT"
cmake --build build-trt --parallel 2
CUDA_VISIBLE_DEVICES='' ctest --test-dir build-trt -R '^inference_trt' --output-on-failure
cmake --install build-trt --prefix "$PWD/sdk" --component sdk
```

설치 후 `find_package(axon REQUIRED COMPONENTS tensorrt)`와 `target_link_libraries(app PRIVATE axon::tensorrt)`를 사용한다. 소비자 환경에서도 CUDA와 TensorRT 라이브러리를 별도로 설치하고 검색 경로를 지정한다. SDK는 NVIDIA 바이너리를 재배포하지 않는다.

## 장치 버퍼와 출력 수명

```cpp
#include <axon/inference_tensorrt.hpp>

auto slot = axon::inference::TensorRTSlot::load(plan_path, trusted_sha256);
auto ctx = slot.arrays();
auto dx = slot.input();
auto dy = slot.output();
auto x = dx.descriptor();
auto y = dy.descriptor();
x.device = y.device = -1;
auto pinx = ctx.empty(x, true);
auto piny = ctx.empty(y, true);
ctx.copy(source_host_array, pinx);  // 같은 ctx에서 준비한 입력
slot.run_pinned(pinx, piny);
auto result = piny.try_read();
if (!result) throw std::runtime_error("output unavailable");
consume(result.bytes());            // 읽기 대여가 끝나기 전에 소비
```

이미 같은 장치의 AXON 생산자가 `dx`를 채운 경우 `slot.run()`으로 장치 출력을 생성할 수 있다. 이어지는 AXON 연산은 `dy`를 입력으로 사용한다. 연산 경계를 넘겨 결과를 보관하려면 `ArrayRead`를 유지한다. 같은 슬롯의 다음 실행은 출력 대여가 끝나야 가능하다. 독립적으로 같은 주소를 다시 포장한 외부 별칭과 원시 포인터 접근은 호출자가 동기화한다.

`Array::try_write(status)`는 전체 저장소의 배타적 쓰기 권한을 획득한다. `commit()`은 완료된 결과를 한 세대로 공개한다. 실제 쓰기나 제출 전에만 `cancel_unwritten()`으로 이전 상태를 보존할 수 있다. 미완료 상태에서 쓰기 권한을 반납하면 결과가 무효화되며 전체 덮어쓰기로만 복구할 수 있다.

슬롯은 [TensorRT의 주소 등록 규약](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/c-api-docs.html)에 따라 고정된 장치 주소를 등록한다. 범위, 256바이트 정렬과 겹침을 확인한다. [비동기 버퍼 수명](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/python-api/infer/Core/ExecutionContext.html)을 지키기 위해 입력과 출력 모두 스트림 완료까지 보관한다. 제출 실패 시에도 스트림을 확인하고 결과를 폐기한다. 동기화 실패 시 슬롯 재사용을 금지한다. 소멸 시에도 완료를 확인하지 못하면 관련 메모리를 프로세스 종료까지 격리하므로 해당 작업 프로세스를 교체해야 한다.

## 합성 실험 재현

저장소 루트에서 NumPy, torch, ONNX를 사용할 수 있는 변환 환경으로 합성 입력과 참조를 만든다.

```sh
export PYTHONPATH="$PWD/benchmarks/inference"
mkdir synthetic-trt && cd synthetic-trt
CUDA_VISIBLE_DEVICES='' python3 -B - <<'PY'
import compare, torch, numpy as np
with torch.inference_mode():
    compare.fixture((6, 32), "mlp")
    x = torch.from_numpy(np.fromfile("input0", dtype="<f4").reshape(6, 32))
    compare.build("ort", "cpu", x, "mlp")
PY
```

전용으로 사용이 승인된 유휴 장비에서만 다음 명령을 실행한다. `trtexec`은 별도 NVIDIA 도구로 AXON 유휴 검사를 거치지 않는다. 직접 만든 엔진의 해시는 빌드 직후 고정한다. 다른 곳에서 받은 파일은 신뢰하는 배포 기록의 해시와 대조한다.

```sh
export CUDA_VISIBLE_DEVICES="$AUTHORIZED_GPU_UUID"
export NVIDIA_TF32_OVERRIDE=0
trtexec --onnx=model.onnx --saveEngine=model.plan --noTF32 --maxAuxStreams=0 --memPoolSize=workspace:128 --skipInference
digest=$(sha256sum model.plan | cut -d' ' -f1)
../build-trt/axon_infer_trt model.plan "$digest" input0 reference0 \
  --cuda-idle --warmup 50 --repeats 1000 --rounds 2
```

| JSON 경로 | 측정 구간 |
| --- | --- |
| `segmented` | 동일한 pinned 입력부터 동기식 H2D, 추론, 동기식 D2H, FP64 합산까지 |
| `pinned` | 같은 입력에서 H2D, `enqueueV3`, D2H를 스트림 하나에 제출하고 마지막에 기다린 뒤 FP64 합산까지 |
| `resident` | 입력이 GPU에 있는 상태에서 실행과 동기화만 측정한다. 검증용 D2H와 합산은 타이머 밖이다. |

앞의 두 경로는 전송량이 같다. 바뀌는 조건은 호출과 동기화 방식이다. 호스트 경로는 구간마다 순서를 뒤집는다. 엔진을 한 번 로드하므로 `first_ns`는 해당 경로의 첫 호출이다. 예열을 포함한 모든 결과에서 유한성, 세대와 원소별 허용 오차 `2e-5 + 1e-4 × abs(reference)`를 확인한다. RSS는 같은 프로세스의 누적 최고치다. 실행기에서 보고한 바이트는 요청한 복사 크기다. 실제 버스 카운터나 GPU 커널별 시간은 별도 계측이 필요하다.

[TensorRT의 정밀도 설정](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html)에 따라 엔진 빌드와 실행의 TF32 설정을 일치시킨다. 위 예시는 FP32 비교용 시험 셸에서만 환경 변수를 지정한다. 기존 엔진을 사용할 때는 그 엔진의 빌드 기록을 확인한다. 10.13.3에서 빌드 시 `NVIDIA_TF32_OVERRIDE=0`을 지정한 뒤 실행 환경에서 해제하자 실행 컨텍스트 생성이 실패한 사례가 있었다. AXON은 환경 변수를 자동으로 변경하지 않는다.

## 합성 모델 실측

[측정한 커밋](https://github.com/MikaAriel/axon/commit/50765dfede758cce7cbb0f0496314e13e8d3dddd)의 설치 SDK에서 위 합성 FP32 MLP와 `axon_infer_trt`를 실행했다. 장치마다 동일한 ONNX로 TensorRT 10.13.3 엔진 한 개를 만들어 두 독립 프로세스에서 재사용했다. 실제 빌드는 C++ API로 `kSTRONGLY_TYPED`를 지정하고 TF32를 끄고 `setMaxAuxStreams(0)`과 작업 공간 한도 128 MiB를 적용했다. 위 `trtexec` 명령은 간편 재현용이다. 선택된 커널이나 엔진 바이트는 달라질 수 있다.

- 입력과 출력은 각각 6 × 32 FP32, 768바이트다. 두 호스트 경로는 호출마다 같은 pinned 입력을 보내고 전체 출력을 받아 FP64로 합산한다. `resident`는 상주 입력에서 실행 완료까지만 재며 검사용 D2H와 합산을 제외한다.
- 장치를 한 번에 한 장씩 사용했다. 호출 스레드는 논리 CPU 한 개에 고정했다. 프로세스마다 경로별 첫 호출을 따로 재고, 50회 예열과 1,000회 측정을 두 구간에서 반복했다. 두 번째 구간에서는 호스트 경로의 순서를 바꿨다. 아래 각 쌍은 독립 프로세스 A / B의 구간 합산 결과이며 단위는 µs다.

| GPU | 동기화 | p50 | p99 |
| --- | --- | --- | --- |
| RTX A4000 (SM86) | 단계별 | 36.85 / 31.03 | 66.61 / 48.26 |
| RTX A4000 (SM86) | 마지막 한 번 | 22.00 / 20.23 | 27.15 / 23.16 |
| RTX PRO 4000 Blackwell (SM120) | 단계별 | 31.06 / 31.44 | 37.39 / 36.60 |
| RTX PRO 4000 Blackwell (SM120) | 마지막 한 번 | 15.13 / 15.07 | 17.10 / 17.15 |

[12개 측정 행](../benchmarks/inference/tensorrt-synthetic.csv)에 준비 시간, 첫 실행, p95, p99.9, 최댓값과 메모리도 기록했다. 엔진 빌드 시간은 장치 단위, 준비 시간과 메모리는 프로세스 단위로 여러 행에 반복된다. 합산하지 않는다. 최고 RSS는 Linux VmHWM이다. 장치 메모리는 별도 프로세스에서 NVML v2의 사용량을 약 10 ms마다 읽은 최댓값으로, 짧은 피크가 빠질 수 있다. 드라이버 예약분은 제외한다.

별도 SDK 시험에서 한 슬롯에 서로 다른 입력 두 개를 차례로 넣었다. 세 경로에서 장치당 1,152개 출력 원소를 검사했다. 최대 절대 오차는 7.16e-7 이하였다. 결과를 읽는 동안 다음 덮어쓰기는 거절됐고 읽기를 끝낸 뒤 재실행됐다.

## 확인한 범위

10.4와 10.13에서 헤더와 런타임 링크, CLI 로드 전 검사를 수행했다. 실제 GPU의 엔진 역직렬화, 실행 및 CUDA 추론 회귀는 10.13.3 환경의 SM86과 SM120에서 확인했다. SM70과 SM75 실기는 미검증이다. 이 CLI는 폐루프 비교용이다. Green Context, CUDA Graph, 분할 DMA, 다중 슬롯, 마감 접수, 자동 가속을 제공하지 않는다. 주기 요청, 경합 부하, WCET와 하드 실시간 보장은 검증 범위 밖이다.
