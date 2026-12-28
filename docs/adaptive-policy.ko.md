# 앱 단위 프로파일과 다음 실행의 계획 선택

[axon_adaptive](../python/axon_adaptive.py)는 명시한 연산과 버퍼만 분석한다.
기존 [실행 계획](automatic-runtime.ko.md), [전송 정책](host-transfer.ko.md),
[RowPlan](heterogeneous.ko.md)의 기본 동작은 유지한다. Python 모듈을
가져올 때 장치를 탐색하거나 프로파일을 읽지 않는다.

## CPU에서 실행해 보기

Linux의 AXON Python 빌드와 NumPy가 필요하다. 아래 예제는 같은 배열을 재사용하고
두 번째 측정에서 입력값을 바꾼다. 실제 도입 전에는 독립 프로세스에서도 시험한다.
`root`는 로컬 사용자가 소유하고 다른 사용자에게 권한이 없는 디렉터리여야 한다.

```python
from pathlib import Path
import axon
import axon_adaptive as adaptive
import numpy as np

root = Path("app-local-policy")
root.mkdir(mode=0o700, exist_ok=True)
rt = axon.Runtime(profile="off", device="cpu")
a = np.arange(256 * 3, dtype=np.float32).reshape(256, 3)
b = np.ones((3, 1), dtype=np.float32)
out = np.empty((256, 1), dtype=np.float32)
job = dict(root=root, app="row-product", calls=1000)

def run(mode):
    return adaptive.profile_matmul(rt, a, b, out, **job, mode=mode,
                                   reference=a @ b, samples=256)

observed = run("observe")
train = run("tune")
a *= -1
test = run("tune")
if train["key"] != test["key"]:
    raise RuntimeError("measurement identity changed")
route = adaptive.publish(
    root, train["key"], train["baseline"], [train["alternative"]],
    train_id=train["run_id"], holdout_id=test["run_id"],
    holdout=(test["baseline"], test["alternative"]), calls=job["calls"],
    mode="tune", device_bytes=0, pinned_bytes=0)
plan = adaptive.prepare_matmul(rt, a, b, out, **job, mode="apply")
for _ in range(job["calls"]):
    plan.execute()
np.testing.assert_array_equal(out, a @ b)
print("published", route, "actual", plan.method)
```

- `off`가 기본이다. `observe`는 현재 CPU 계획만 측정한다. `tune`은
  `Runtime.prepare_matmul(method="auto")`와 나머지 한 방식(`direct` 또는
  `prepared`)의 순서를 매회 교대한다. 두 모드 모두 전달한 `out`에 쓴다.
  공개 API로 바인딩하고 준비 직후 한 번, 각 측정 직후 한 번씩 출력 객체와
  유한한 참조값의 원소별 일치를 확인한다. NaN과 허용 오차가 필요한 수치 비교는
  이 보수적인 CPU 예제에서 제외한다. 측정과 저장은 준비 단계 바깥에서 수행한다.
- `raw_ns`는 각 계획의 워밍업 후 `execute()` 시간이다. 검증은 측정 구간 밖에
  있다. `setup_ns`는 이미 생성한 Runtime의 준비 시간이며 후보에만 실제
  키 계산·조회 시간 `lookup_ns`를 더한다. 파일이 없는 첫 조회로 다음 실행의
  파일 적중 비용을 예측할 수 없다. 실행 횟수 `calls`와 측정 수 `samples`
  (100~4,096)는 별개다. p50·p99는 nearest rank다.
- `publish`의 반환값이 `None`이면 새 규칙을 쓰지 않는다. 기존 규칙의 무효화는
  명시적으로 요청한다. `apply`는 새 계획을 준비할 때만 규칙을 읽는다.
  반환값은 기존 AXON 계획이며 반복 중 정책 조회나 Python 프록시를 추가하지
  않는다. 준비한 계획의 입력, 출력, 수명, 동시 호출 규약도 그대로 적용한다.
- CPU 어댑터는 프로파일·별도 튜닝·기한을 끈 CPU Runtime과 C 연속·정렬된
  FP32/FP64 2차원 행렬에 한정한다. 쓰기 가능한 출력은 두 입력과 겹치면 안 된다.
  레이아웃과 64바이트 경계 내 오프셋이 달라지면 새 키를 생성한다.
  입력값, 배열 주소와 가중치는 저장하지 않는다.

## 의존성과 메모리 재사용

[Recorder 예제](adaptive-events.ko.md)의 JSONL과 `finish()`에서 읽은
`seen`, `dropped`를 함께 보관한다. 단일 생산자의 완전한 비샘플링 구간에서만
의존성을 분석한다. 아래 5건은 해당 예제에만 맞는 수치다.

```python
import json
import axon_adaptive as adaptive

with open("events.jsonl", encoding="utf-8") as stream:
    events = [json.loads(line) for line in stream]
graph = adaptive.analyze(events, seen=5, dropped=0)
print(graph["graph"], graph["dependencies"], graph["dirty"])
```

최대 4,096건이다. 단조 시계의 겹침, 실패·유실, 버전 역행, 미지정 버퍼,
슬롯을 반환하기 전의 세대 변경, 불완전한 획득·반환은 거부한다.
버퍼 표의 인덱스로 간선을 연결한다. 간선은 선행 순번, 후행 순번, 버퍼 인덱스,
의존성(RAW·WAR·WAW)이며 재사용 거리는 같은 버전을 연속으로 읽은 이벤트의
순번 차이다. 변경 범위는 순번, 버퍼, 변경 후 버전, 바이트 오프셋과 길이다.
버퍼의 `size`는 패딩을 포함하는 주소 구간 크기다. `read_bytes`와 `write_bytes`는
패딩을 제외한 논리적 접근량이다. 실제 PCIe 바이트는 이벤트 전송 카운터와
가중치 통계로 별도 확인한다.

- `transient=[(id, generation), ...]`은 앱에서 다른 참조가 없음을 확인한
  임시 버퍼만 지정한다. CPU 전용, 고정 슬롯 미사용, 동일 레이아웃, 초기화 후
  읽기, 이전 반환 이후 획득 조건을 만족할 때 `alias_hints`에 후보를 남긴다.
- `copy_ns={(device, bytes): measured_ns}`에는 같은 장치와 정확한 크기에서
  검증된 H2D 비용을 넣는다. GPU 가중치 변경과 다음 읽기 사이에 관측한
  독립 CPU 행렬곱 시간이 충분한 경우만 `prefetch_hints`로 제안한다. 연속
  변경을 합친 전송 시간이나 빈 시간을 추정해 더하지 않는다.
- 두 제안 모두 실제 저장소를 재바인딩하거나 비동기 복사를 제출하지 않는다.
  실행자는 별칭·정렬·소유권과 CPU/GPU 가시성, 완료 펜스, 동기화와 예산을
  다시 검증해야 한다. 다른 스레드의 사용 여부는 한 구간으로 입증할 수 없다.

## GPU·혼합 그래프 적용 조건

`workload_key`는 앱, 그래프 해시, dtype, shape, 작업 종류, 장치 UUID에서
파생한 토큰, 드라이버, ABI, 토폴로지, 반복 횟수, 버전을 묶는다.
`cuda_key(rt, app=..., graph=graph["graph"], dtype="f32", shape=(M,K,N),
workload=..., calls=...)`는 기존 전송 계층이 조회하는 CUDA 장치와 라이브러리
식별값, CPU와 PCIe·NUMA 정보를 재사용한다. CUDA 컨텍스트가 필요한 명시적
호출이므로 시험이 허용된 장치에서만 사용한다. 그래프 해시는 이벤트 순서,
연산·형상·행 분할, 버퍼 의존성과 변경 구조를 반영하며 시각은 제외한다.

고정 가중치 2개와 호스트 입력 1개를 쓰는 단일 자동 전송 슬롯은
`cuda_key`에 `staged=(x, a, b)`, 실제 준비된 `graph_mode`(`chained` 또는
`replay`), `shape=(M,K,H,N)`을 전달하면 기존 전송 정책의 검증 결과도
키에 포함한다. 전송 정책이 손상됐거나 현재 환경과 다르면 키 생성을 거부한다.
기존 타일 정책의 독립 부팅 검증과 전송 경로 선택은 그대로 유지한다.

`choose(baseline, candidates, mode="tune", calls=..., pinned_bytes=...,
device_bytes=..., bar_bytes=...)`에 최대 16개 대안과 동일 조건의 기준
`Candidate`를 전달한다. CPU, DMA, pinned, mapped·zero copy, GDRCopy,
장치 버퍼 재사용, CPU/GPU 행 분할 등을 비교할 수 있다. 경로 이름만으로
지원 여부를 판단하지 않는다. GPU 경로의 실제 제출은 기존 엔진이 담당하며
Python CPU 어댑터는 장치나 전송 경로를 바꾸지 않는다.

1. 각 후보는 실제 출력 정확성 `correct`, 경합·별칭·소유권·가시성 검증
   `ordered`, 현재 사용 가능성 `available`을 명시해야 한다. 검증 주체는
   호출자다. 모두 기본값이 거짓이다. 메모리는 실제 최대 필요량을 바이트로
   입력한다. GDRCopy는 64 KiB 이상의 BAR와 장치 메모리, pinned·staged는 고정 호스트와
   장치 메모리가 필요하다. 공유 메모리 장치는 물리적 합산 한도를 호출자가
   별도 검사한다. 확인할 수 없으면 해당 경로를 제외한다.
2. 준비 비용과 출력 완료까지 측정한 p99에 기반한다. CPU·GPU 연산, 전송,
   큐, 대기의 중복 없는 결합 비용을 알면 합계에서 확인된 병렬 중첩만 뺀다.
   점수는 `setup_ns + calls * max(p99_ns, 결합 비용)`이다. 동일 표본 수에서
   이 점수와 준비 포함 p99 비용이 모두 낮고, 준비 포함 p50 비용·반복 p50·p99·
   기한 초과 횟수가 악화되지 않아야 한다. 이는 실행 전체의 p99를 예측하는
   통계 모형이 아니다. 기한 지정 시 p99와 결합 비용 중 큰 쪽과 누락 0건도 확인한다.
   `realtime=True`에서 자동 전환은 비활성화한다.
3. 학습과 별도 검증의 각 경로에 최소 100건 및 서로 다른 원자료 해시가
   필요하다. 검증에서 다른 후보로 바꾸지 않는다. 해시 차이로 독립 실행이나
   출력 정확성이 증명되지는 않는다. 별도 프로세스·입력·부팅 여부와 꼬리
   지연의 표본 수를 원자료에서 확인한다.
4. 다음 실행에서 `resolve(root, key, baseline.route, allowed=..., mode="apply",
   calls=..., pinned_bytes=..., device_bytes=..., bar_bytes=...)`는 현재
   안전한 경로 목록과 예산을 다시 확인한다. 기한을 사용했다면 같은
   `deadline_ns`도 전달한다. 불일치·만료·손상·지원 미확인 시 기준 경로를
   돌려준다. 호출자는 기준 경로 자체의 안전성도 확인해야 한다.

## 저장과 원복

`root/<key>.json`은 현재 세대와 이전 세대를 합쳐 최대 16 KiB다.
디렉터리 잠금, 임시 파일 동기화, 원자적 교체와 디렉터리 동기화를 사용한다.
사용자 전용 일반 파일만 허용한다. 체크섬은 손상을 확인하며 작성자 인증은
제공하지 않는다. 신뢰하는 로컬 디렉터리에 직접 검증한 자료만 둔다.
유효 기간은 기본 1시간이며 `ttl_s`로 최대 7일까지 설정한다. 앱 계약이
바뀌면 `version`을 올리고 재측정한다. `adaptive.rollback(root, key,
mode="apply")`는 한 세대 되돌리고 이전 세대가 없으면 규칙을 비활성화한다.
이미 바인딩된 계획에는 영향을 주지 않는다.
