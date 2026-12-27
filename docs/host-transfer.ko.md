# CUDA 호스트 전송

Linux에서 CUDA를 켜고 빌드한 AXON 확장과 호환 GPU가 필요하다. 기본 Python 휠은 CPU용이다. [자동 실행 계획](automatic-runtime.ko.md)의 장치 선택과 CUDA 슬롯의 전송 방식은 별개다. 전송 프로파일을 설치해도 CPU 계획이 CUDA로 전환되지는 않는다.

## 일반 NumPy 입력

```python
import axon
import numpy as np

rt = axon.Runtime(device="cuda")
x = np.ones((94240, 7), dtype=np.float32)
a = rt.cuda.upload(np.ones((7, 32), dtype=x.dtype))
b = rt.cuda.upload(np.ones((32, 7), dtype=x.dtype))
out = np.empty_like(x)
slot, = rt.prepare_cuda_slots([x, a, b], stage_host=True, mode="chained",
                              expected_calls=1000)
for _ in range(1000):
    slot.execute(x, out=out)
print(rt.last_selection)
print(slot.diagnostics())
```

입력 하나가 바뀌고 가중치는 GPU에 남는다. 슬롯 하나는 한 번에 한 호출자만 사용한다. 실행 중 배열을 바꾸거나 크기를 조정하지 않는다. `with slot.borrow(x) as y:` 안에서 장치 결과를 소비하면 호스트 다운로드를 생략할 수 있다. 슬롯을 반환하기 전에 소비를 완료한다.

| 선택 | 페이지 고정 버퍼의 슬롯당 데이터 크기 | 반환 방식 |
| --- | --- | --- |
| `stage_host=True, transfer="whole"` | 입력 + 출력 | 입력과 출력을 각각 복사한다. 기존 `out`을 재사용할 수 있다. |
| `stage_host=True, transfer="tile_in", tile_bytes=262144` | 타일 2개 + 출력 | 입력을 나누어 옮긴다. 다운로드를 마치고 `out`에 복사한다. |
| `stage_host=True, transfer="tile_private", tile_bytes=262144` | 타일 2개 | 양방향으로 타일을 재사용한다. 새 배열을 반환하며 `out`을 받지 않는다. |
| `stage_host=False` | 호환되는 기존 고정 배열을 직접 사용 | 같은 컨텍스트의 `rt.cuda.pinned`로 만든 겹치지 않는 입력과 명시적 `out`은 지원되는 경우 한 번 기다린다. 일반 배열은 기존 복사 경로를 쓴다. |

타일은 4 KiB 배수로 4 KiB부터 16 MiB까지 지정한다. `chained`와 `replay`에서 지원한다. 전송 순서는 하나의 스트림에서 유지하며 타일을 재사용할 때 이벤트를 기다린다. 작은 입력에서는 대기가 늘 수 있다. 변경 가능한 입력은 마지막 읽기까지 GIL을 유지한다. 표에는 페이지 올림, 일반 배열, 장치 메모리, CUDA 내부 할당이 빠져 있다. `rt.cuda.diagnostics()`에서 `pinned_reserved_bytes`를 확인한다.

## 고정 가중치의 FP32 배치 행렬곱

```python
w = np.eye(128, dtype=np.float32)
frames = np.ones((32, 128, 128), dtype=np.float32)
dest = np.empty_like(frames)
plan = rt.prepare_gemm_pipeline(128, w, slots=2)
plan.reserve_async(32, transfer="duplex")
ticket = plan.submit(frames, out=dest)
result = ticket.wait()
print(plan.diagnostics())
```

`duplex`는 두 슬롯과 업로드·계산·다운로드 스트림을 쓴다. 입력은 제출할 때 복사한다. 완료 전에는 다음 배치를 제출할 수 없다. `wait()`가 결과를 쓰며, 결과를 버리려면 대신 `discard()`로 작업을 회수한다. 고정 메모리 예산이 부족하면 대체 경로를 쓸 수 있다. `transfer`와 `fallback`으로 실제 경로를 확인한다. 전체 호스트 예산을 확보할 수 없으면 준비가 실패할 수 있다.

## 전송 프로파일 만들기

기본 `transfer="auto"`는 검토된 기록이 없으면 기존 전체 전송을 유지한다. 한 슬롯, 호스트 입력 하나와 서로 다른 장치 가중치 두 개, 1,000회 이상 반복, 일반 또는 처리량 정책의 일치하는 기록에서만 `tile_in`을 선택한다. 실시간 정책에 적용하지 않는다. `transfer="whole"`로 명시하면 조회하지 않는다.

다음 명령은 소스 트리에서 실행한다. `collect`와 `review`는 전용 시험 GPU에서 실행하며, 각 부팅마다 파일명을 바꿔 같은 조건을 수집한다. `verify`는 저장된 원자료를 오프라인에서 다시 계산한다.

```sh
python3 -B tools/benchmark_gpu_transfer.py collect boot1.json --rows 94240 --columns 7 --hidden 32 --tile-bytes 262144 --calls 1000 --pairs 6
python3 -B tools/benchmark_gpu_transfer.py verify boot1.json
# 독립된 두 부팅에서 boot2.json과 boot3.json을 추가 수집한 뒤 진행한다.
python3 -B tools/benchmark_gpu_transfer.py review reviewed.json boot1.json boot2.json boot3.json
python3 -B tools/benchmark_gpu_transfer.py verify reviewed.json
python3 -B tools/benchmark_gpu_transfer.py install reviewed.json
```

부팅별로 두 입력 시드 모두에서 6쌍 중 5쌍 이상 이기고, 준비를 포함한 총시간 중앙값이 10% 이상 줄어야 한다. 블록별 p99의 중앙값은 5% 넘게 증가할 수 없다. `--deadline-us`를 지정하면 초과 건수도 늘지 않아야 한다. 세 부팅 이상과 추가 자동 선택 재측정이 필요하다. 해시는 일관성을 검사하므로 신뢰하는 출처의 파일만 설치한다.

기본 저장 위치는 `~/.local/share/axon/gpu/transfers/installed/<device_key>.json`이다. `AXON_TRANSFER_PROFILE_DIR`로 설치와 조회 위치를 함께 바꾼다. 동일 장치의 규칙을 한 번에 설치한다. 교체 시 `install --replace`가 이전 버전을 보관하며 `rollback DEVICE_KEY PREVIOUS_VERSION`으로 되돌린다. 장치, 빌드, 환경, 형상 또는 호출 수가 맞지 않으면 자동 적용하지 않는다.
