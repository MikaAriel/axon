# 준비 단계에서 적용하는 CPU 실행 정책

같은 입력·출력 버퍼에 행렬곱을 반복하는 앱에서 사용한다. 기본 설정은 기존 동작을 유지한다.
런타임에 넘기는 프로파일은 한 앱과 한 버전의 **직접 측정한 총시간**을 근거로 한다.
고정 주소·입력값·가중치를 정책에 보관하지 않는다.

## 최소 사용법

아래 코드는 빈 디렉터리에서도 실행된다. 실제 적용은 본인 소유의 지속적인 전용 디렉터리를 사용한다.

```python
import tempfile
import numpy as np
import axon
import axon_adaptive as adaptive

with tempfile.TemporaryDirectory() as root:
    cfg = adaptive.Profiles(root, app="sensor", version=1)
    rt = axon.Runtime(profile=cfg, device="cpu")
    w = np.ones((512, 16), np.float32)
    w.flags.writeable = False
    frame = np.empty((16, 1), w.dtype)
    out = np.empty((512, 1), w.dtype)
    plan = rt.prepare_matmul(w, frame, out, expected_calls=512)
    print(rt.adaptive_status, rt.last_selection["reason"], plan.method)
    for i in range(512):
        frame.fill(i)
        assert plan.execute() is out
        assert out[0, 0] == 16 * i

    # 독립 진단 구간에서만 사용한다.
    watch = adaptive.observe_plan(plan, sample_every=31, capacity=32)
    for i in range(512):
        frame.fill(i)
        watch.execute()
    seen, dropped, lines = watch.finish()
    assert (seen, dropped, len(lines.splitlines())) == (512, 0, 17)
    plan.execute()
```

- 읽기 전용 W를 쓰는 관찰기는 한 번만 예약한 이벤트 배열에 기록한다.
  표본 누락과 용량 초과를 구분한다. 구간이 끝나면 원래 `plan.execute()`를 사용한다.
  관찰을 끈 실행과 적용된 실행은 기존 네이티브 함수를 그대로 호출한다.
- `adaptive.Profiles`는 명시적으로 선택한다. `profile="off"`는 기능을 끈다.
  `rt.prepare(lambda a, b: a @ b, ...)`의 가변 입력과 상수 스냅샷, 체인, 명시한
  장치·메서드·공급자, 자동 출력 할당은 고정 버퍼의 영수증을 사용하지 않는다.
  실시간 모드와 기한 지정은 새 프로파일과 함께 사용할 수 없다.
- CPU에서 실제 적용 가능한 후보는 양의 반복 수와 호출자 소유의 2차원 FP32·FP64 출력,
  정렬된 연속 입력을 사용하는 AXON 행렬곱이다. 기본 `prepared`에서 `direct`로 바꿀 때
  독립 검증을 요구한다. 호출 수 1은 꼬리 표본 기준상 진단만 가능하다.
  입력 배열을 다른 스레드에서 변경하지 않는다. 실행 중 출력의 동시 접근은 호출자가 통제한다.
- 현재 런타임의 첫 준비만 `fresh`로 인정한다. 앱 시작 시 새 프로세스에서 생성한다.
  준비된 CPU 컨텍스트에서 **새 계획을 바인딩**할 때는 `new_shape`만 허용한다.
  같은 계획의 재실행 `reuse` 기록만으로는 준비 경로를 바꾸지 않는다.
  이전에 같은 프로세스의 다른 Runtime이 만든 외부 상태를 자동 추적하지 않는다.

## 저장과 갱신

1. `adaptive.matmul_key(rt, w, frame, out, app="sensor", calls=512, version=1)`로
   식별한다. 실험에서는 `profile="off"`를 사용한다. 현재 바이너리·정책 소스·하드웨어·CPU
   affinity·스레드 환경·버퍼 배치·캐시 크기·예산까지 일치해야 한다.
2. [총시간 검증 규칙](adaptive-total.ko.md)에 따라 앱의 준비·탐색·전송과 마지막 결과 소비를
   직접 측정한다. 강제 경로 비교는 탐색용이다. 실제 정책 조회 비용이 빠진 수치로는 게시하지 않는다.
   `publish_total`에서 CPU 기준 경로는 `cpu`, 대안은 `direct`다. 소유자가 측정 자료의
   진위와 세션의 독립성을 검증해야 한다. 파일 지문은 손상 검출용이다.
3. 실행 중 읽기는 없다. 생성과 명시적 `rt.reload_adaptive()`만 프로파일 디렉터리를 읽는다.
   준비 시 비어 있지 않은 인덱스는 최초 키 계산에서 시스템 정보와 모듈 파일을 읽을 수 있다.
   동시에 다시 불러와도 각 준비는 한 세대를 사용한다. 기존 계획은 교체하지 않는다.
4. 전용 디렉터리 권한은 0700, 파일은 0600으로 둔다. 최대 128개 항목, 파일당 16KiB,
   직렬화 기준 총 2MiB다. Python 객체 크기나 RSS 상한을 뜻하지 않는다.
   손상·초과·잠금 충돌 시 해당 세대 전체가 비활성화된다. 만료는 준비 때 다시 확인한다.
   캐시는 세대별 최대 128개 바인딩 조건을 저장한다. 롤백은
   `adaptive.rollback_total(root, key, "fresh", mode="apply")` 후 다시 로드하고 준비한다.
   같은 Runtime에서 첫 준비 상태는 되돌리지 않는다. 다음 시작에도 사용할 수 있다.

## 연결 기능

- [CPU 그래프 수명과 명시적 임시 공간 재사용](graph-lifetime.ko.md)
- [CUDA 배치의 두 슬롯과 가중치 구간 갱신](adaptive-duplex.ko.md)
- [설치 wheel 실측과 재현 절차](../benchmarks/adaptive-execution-20261228/README.ko.md)
