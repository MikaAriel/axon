# 동일한 TensorRT 엔진의 직접 실행과 AXON 비교

이 실험은 **동일한 GPU에서 한 번 만든 plan 파일을 재사용할 때, 실행기와 입출력 관리에 따라 지연이 어떻게 바뀌는지** 측정한다. PyTorch 학습, AXIR의 CNN 지원, 서비스 전체의 지연을 이 표에서 추론할 수 없다.

| 실행기 | 측정 구간 |
|---|---|
| `direct` | TensorRT C++ 직접 호출. 고정 pinned 입력에서 같은 스트림에 H2D, enqueueV3, D2H를 제출하고 동기화 한 번 후 호스트에서 전체 출력을 FP64로 합산한다. |
| `axon` | `TensorRTSlot::run_pinned`로 같은 순서를 수행한다. AXON의 버퍼 접근 검사와 출력 읽기 임대 취득을 포함하고 같은 C++ 합산 코드를 쓴다. |
| `segmented` | 같은 AXON 슬롯에서 명시적으로 복사, 실행, 복사를 호출한다. 단계별 동기화 비용을 분리하는 대조군이다. |
| `python` | TensorRT Python 바인딩과 PyTorch의 고정 pinned·장치 버퍼로 같은 스트림 전송과 동기화 한 번을 수행한다. NumPy FP64 합산과 Python 호출 비용이 포함된다. |
| `direct-resident`, `axon-resident` | 입력을 미리 전송한다. 실행과 스트림 동기화만 측정하고 검증용 출력 다운로드와 합산은 타이머 밖에서 수행한다. |

한 요청마다 입력을 바꾼다. 준비된 pinned 버퍼에 입력을 채우는 호스트 복사와 첫 CUDA 승인 검사는 시간 밖이다. `prepare_ns`에는 실행기별 초기화 범위 차이가 있고 Python 가져오기는 제외된다. 전체 프로세스 시작부터의 시간이나 모델 변환 시간으로 해석할 수 없다. C++의 메모리 수치는 getrusage로 수집하므로 exec 이전의 최대 사용량을 포함할 수 있다. Python의 VmHWM과 직접 비교해 메모리 절감률을 산출하지 않는다. 각 요청 뒤의 검증도 타이머 밖이다. 따라서 전체 처리량은 이 지연의 역수로 계산할 수 없다.

## 입력과 정확성

- [생성기](trt_pair_export.py)는 PyTorch CPU로 32행의 입력과 참조 logits를 만들고 요청마다 시작 행을 회전한다. 첫 입력 세 개는 A→B→A이다. 생성 시 입력과 가중치 파일을 고정하고 네트워크 접근을 요구하지 않는다. ONNX opset 17, 정적 FP32 입출력 두 개를 사용한다.
- `mlp`는 6×32 입력과 32→64→32 ReLU MLP를 사용한다. 허용 오차는 절대 2e-5 및 상대 1e-4이다.
- `resnet18-b1`, `resnet18-b32`는 [TorchVision의 ImageNet-1K V1 가중치](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)를 사용한다. 입력을 150,528열로 펴고 네트워크 내부에서 3×224×224로 복원한다. 배치 1과 32 각각 전체 모델의 1,000개 logits를 검증한다. 두 공개 이미지에서 자른 32개 뷰를 사용하므로 독립된 32개 이미지나 ImageNet 정확도 시험으로 간주할 수 없다. 절대 2e-4 및 상대 1e-4의 허용 오차와 동일한 top-1을 요구한다.
- 모든 첫 호출, 예열, 표본에서 모든 원소의 유한성과 허용 오차를 확인한다. 각 실행기의 마지막 합계도 서로 비교한다. [쌍별 검증기](trt_pair_verify.py)는 입력·plan 변경, 호출 수 누락, 시간 경계 혼합, 비정상 분위수, 순서 변경 및 집계 차이를 거절한다. 위치별 중앙값은 새 프로세스마다 계산하고, 속도 배수는 각 쌍의 대조군 p50 ÷ AXON p50의 중앙값으로 표시한다. 10쌍 이상은 프로세스 쌍을 재표집한 95% 구간도 계산한다.
- 로컬 재검증에서 ONNX Runtime 1.24.4 CPU 공급자와 PyTorch 2.10의 최대 절대 오차는 MLP 2.39e-7 이하, ResNet-18 B1 1.82e-5 이하, B32 1.53e-5 이하였고 top-1이 일치했다. 이 확인은 MLP·B1의 32가지 시작 위치와 첫 위치 재방문, B32의 0→1→0 위치를 사용했다. 장치 성능 판정에는 포함하지 않는다.

## 재현 순서

Linux x86-64의 C++23 빌드와 CUDA 12, TensorRT 10.13.3 SDK가 필요하다. [기존 TensorRT 설치 절차](../../docs/inference-tensorrt.ko.md)에서 SDK·CUDA 경로를 준비한다. Python 예시는 Python 3.12, torch 2.10, torchvision 0.25, ONNX 1.20.1, NumPy, Pillow와 TensorRT Python 10.13.3.9를 사용한다. 시험에서 사용한 NVIDIA 배포 파일은 코어·파서·빌더와 바인딩이 10.13.3.9, Python 바인딩이 로드하는 플러그인 공유 라이브러리가 10.13.3.9.post1이다. 모델은 사용자 정의 플러그인을 사용하지 않는다.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_INFERENCE=ON -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=OFF \
  -DAXON_WITH_CUDA=ON -DAXON_WITH_CUDA_OPS=ON \
  -DAXON_WITH_TENSORRT=ON -DAXON_TENSORRT_ROOT="$TRT_ROOT" -DAXON_BENCH_METAL=ON
cmake --build build --target axon_infer_trt_pair --parallel 2
b=benchmarks/inference
python3 -B "$b/trt_pair_test.py"
```

선택형 이미지 시험은 공개 원본의 이용 조건을 확인하고 로컬에 내려받아 사용한다. 가중치와 이미지, 변환한 모델, 엔진은 Git에 넣지 않는다.

```bash
d=$(mktemp -d)
curl -fLsS https://download.pytorch.org/models/resnet18-f37072fd.pth -o "$d/resnet18-f37072fd.pth"
curl -fLsS https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg -o "$d/dog.jpg"
curl -fLsS https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog2.jpg -o "$d/dog2.jpg"
CUDA_VISIBLE_DEVICES= python3 -B "$b/trt_pair_export.py" "$d/data" --resnet-assets "$d"
```

MLP만 사용하려면 다운로드를 생략하고 생성 명령에서 `--resnet-assets`와 값을 제거한다. 아래 빌드·실행에도 각각 `--cases mlp`를 지정한다. 모델과 plan은 직접 만든 신뢰할 수 있는 로컬 파일만 사용한다. 같은 디렉터리에 둔 해시는 파일 교체를 탐지하는 대조값이며 제작자를 인증하지 않는다. 다른 GPU에서는 전용 폴더에 plan을 새로 생성한다.

```bash
export AXON_TEST_CUDA=1 CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?set a full idle GPU UUID}"
python3 -B "$b/trt_pair_build.py" "$d/data" "$d/plans" --cuda-idle
python3 -B "$b/trt_pair_run.py" "$d/data" "$d/plans" --cuda-idle \
  --binary build/axon_infer_trt_pair --cases mlp resnet18-b1 resnet18-b32 \
  --routes direct axon --pairs 10 --warmup 100 --repeats 2000 > "$d/paired.jsonl"
python3 -B "$b/trt_pair_verify.py" --paired "$d/paired.jsonl"
```

전송 진단은 `--routes direct axon segmented direct-resident axon-resident python`과 짧은 별도 창을 사용한다. 매 쌍의 순서를 뒤집고, 실행마다 새 프로세스를 만든다. 승인된 유휴 GPU 한 대에서만 실행하고 외부 예약을 별도로 확인한다. 초기 예비 실행 중 한 건은 직전 프로세스 종료 직후 유휴 확인에 실패해 제외했다. 이후 버전은 이전 자식의 지연 표본을 고려해 NVML의 표시·프로세스·활동 검사를 0.6초 간격으로 총 세 번 수행한다. 표시 활성이나 다른 사용자 프로세스가 확인되거나 상태 조회가 실패하면 즉시 중단한다. 기기를 독점하거나 실행 중 경쟁을 방지하는 기능은 제공하지 않는다. 실패한 쌍은 별도 기록하고 두 경로를 모두 포함하는 새 실행으로 재검증한다.
