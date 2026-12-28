# Adaptive Workload Profiler

같은 프레임을 반복 처리할 때 준비 비용과 데이터 이동까지 포함해 실행 계획을 비교한다.
CPU 고정 행렬곱의 [준비 단계 프로파일 적용과 총시간 검증](adaptive-execution.ko.md)은 선택 기능이다.
기본값은 꺼짐이다. 호출자가 지정한 AXON 연산만 관찰한다.
실행 중인 계획을 교체하지 않고 다음 준비 단계에서 검증된 결정을 읽는다.

## Python에서 관찰하기

Linux CPU wheel의 `axon_adaptive`를 사용한다. 아래는 고정 가중치 W와 가변 입력 X를 사용하는
`out = W @ X` 예제다. 기존 `plan.execute()`와 같은 NumPy 출력 버퍼를 돌려준다.

```python
import json
import numpy as np
import axon
import axon_adaptive as adaptive

rt = axon.Runtime(device="cpu", profile="off")
w = np.ones((512, 16), dtype=np.float32)
w.flags.writeable = False
x = np.ones((16, 1), dtype=w.dtype)
out = np.empty((512, 1), dtype=w.dtype)
plan = rt.prepare_matmul(w, x, out, expected_calls=256)
watch = adaptive.observe_plan(plan, op=7, capacity=512, sample_every=1)
for i in range(256):
    x.fill(i)
    assert watch.execute() is out
seen, dropped, lines = watch.finish()
events = [json.loads(s) for s in lines.splitlines()]
graph = adaptive.analyze(events, seen=seen, dropped=dropped)
print(graph["graph"], len(graph["reuse_distances"]))
```

- 이 관찰기는 2차원 CPU 기본 계획용이다. W는 읽기 전용으로 고정하고 다른 뷰에서도 바꾸지 않는다.
  X와 출력은 매 호출 새 버전으로 간주한다. 관찰기마다 논리 ID의 범위가 독립적이다.
  패킹된 상수, 배치, CUDA, 여러 연산의 통합 의존성 기록은 이 래퍼의 범위 밖이다.
- 호출 경로에 Python 콜백을 넣지 않는다. 이벤트 저장 용량은 2~4,096의 2의 거듭제곱이다.
  Python 동기 관찰기는 사전 할당한 배열 한 곳에 기록한다. 종료 후 JSON으로 변환한다.
  종료 시 원래 계획은 계속 사용할 수 있다. 타임스탬프 차이는 네이티브 진입 후 검증과 GIL 재획득을 포함한다.
  별도 커널 시간은 측정하지 않아 `cpu_ns=0`으로 남긴다.
- 긴 관찰은 `sample_every=31`처럼 일부만 기록할 수 있다. 첫 번째 이후 매 31번째를 남긴다.
  용량을 초과한 기록은 버리고 개수를 반환한다. 부분 표본으로 버퍼 수명이나 의존성을 확정하지 않는다.
- [관찰·튜닝·적용 예제](adaptive-policy.ko.md)는 `profile_matmul`로 원래 CPU 선택과 직접 호출 또는 준비형 계획을 대조한다.
  `publish`는 독립 검증 자료를 요구한다. `prepare_matmul(..., mode="apply")`가 읽는 파일은
  사용자 소유 전용 디렉터리의 `<키>.json`이다. `mode="off"`로 원래 경로를 사용하거나
  `rollback(root, key, mode="apply")` 후 다시 준비한다. 운영 중인 계획에 자동 반영하지 않는다.

## C++에서 그래프와 장치 측정하기

1. [RowPlan 예제](adaptive-events.ko.md)대로 `AXON_WITH_ADAPTIVE=ON`을 설정한다.
   `Recorder`에 고정 크기 링, 표본 주기와 소비 함수를 지정하고 `Scope` 안에서 기존 계획을 실행한다.
   생산자는 한 번에 한 스레드다. 동시 생산자는 기록기를 분리한다.
   비동기 모드에서는 소비 스레드가 집계하며 파일 출력도 소비자에서만 수행한다.
   실행 계획 자체의 동기화와 드라이버 내부 비용은 남아 있다.
2. 완전한 단일 생산자 기록으로 RAW·WAR·WAW 의존성, 가중치 버전, 변경 구간, 재사용 거리와 수명을 계산한다.
   명시적 해제 이후의 임시 CPU 공간 재사용과 선행 전송 가능 구간은 제안만 반환한다.
   별칭을 실제 생성하거나 DMA를 선제 제출하지 않는다.
3. `axon::hetero::select`의 [측정 기반 오버로드](../include/axon/adaptive_select.hpp)는
   기존 배치 정보와 메모리 한도를 사용한다. GPU가 보유한 가중치, CPU 전용, 고정 버퍼, DMA,
   지원되는 mapped와 GDRCopy, 행 분할을 실제 완료 시간으로 비교한다.
   직접 접근의 정렬·소유권·완료 순서와 정확성은 호출자가 검증한다. 현재 경로를 재확인할 수 없으면 제외한다.
   동기 실행에서 측정한 대기나 전송을 다시 더하지 않는다. 기존 기본 선택기와 원격 Fabric 배치는 유지한다.
   다중 노드 자동 튜닝은 지원하지 않는다.
4. [CUPTI 진단](adaptive-activity.ko.md)은 추가 옵션이다. 외부 연산 ID와 CUDA API, 복사, 커널을 연결한다.
   CPU 시계와 GPU 시계를 직접 빼지 않는다. NVTX와 CUPTI를 이용한 진단은 성능 비교와 분리한다.

### 장치 프로파일

기존 CPU 검사 결과에 GPU 한 장의 PCIe·NUMA·BAR1·VRAM 정보를 추가한다.
GPU 옵션을 생략하면 GPU를 조회하지 않는다. 다음 명령은 격리한 시험 GPU 한 장만 보이는 환경을 가정한다.
`GPU_ID`는 동일 장치의 물리 번호 또는 UUID다. 출력 파일에는 UUID와 PCI 주소의 해시만 남는다.

```bash
python3 tools/device_profile.py adaptive --inspect build/axon_profile --gpu "$GPU_ID" > device.json
for i in 1 2 3; do
  build/axon_pcie_bench --run "$i" adaptive > "pcie-$i.jsonl"
done
python3 tools/device_profile.py adaptive-links device.json pcie-{1,2,3}.jsonl > links.json
```

`links.json`은 첫 접근, 반복 완료 p50·p99, 제출 시각, 제출 스레드 CPU 시간,
방향별 논리 바이트와 확인한 기능을 담는다. 모델명은 같은 모델의 실물 두 장을 구별하지 못한다.
수집자가 동일한 UUID와 실행 환경을 유지해야 한다. 지원 정보가 없으면 미확인으로 남긴다.
이 파일은 분석 자료이며 실행 규칙을 설치하지 않는다.
[검증 데이터와 재현 절차](../benchmarks/adaptive-20261228/)에서 조건과 한계를 확인할 수 있다.

### 설계 출처와 배포 범위

- [Unreal RDG](https://dev.epicgames.com/documentation/en-us/unreal-engine/render-dependency-graph-in-unreal-engine)의
  일시 자원 수명, [StarPU](https://starpu.gitlabpages.inria.fr/features.html)의 데이터 위치·예측 비용,
  [TVM MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html)의
  후보 탐색 개념을 참고했다. 구현은 AXON 자료형과 측정기 위에 작성했다.
- [Unreal EULA](https://www.unrealengine.com/en-US/eula/unreal),
  [StarPU의 개발 트리 LGPL 및 일부 릴리스 BSD 안내](https://starpu.gitlabpages.inria.fr/download.html),
  [TVM의 Apache 2.0 라이선스](https://github.com/apache/tvm/blob/main/LICENSE)를 검토했다.
  해당 엔진의 코드·헤더·바이너리를 포함하지 않는다.
- [NVIDIA CUPTI](https://docs.nvidia.com/cupti/main/main.html)는 선택한 설치 환경의 SDK와 라이브러리를 사용한다.
  [CUDA 라이선스](https://docs.nvidia.com/cuda/eula/index.html) 적용 대상인 SDK나 드라이버를 CPU wheel에 포함하지 않는다.
