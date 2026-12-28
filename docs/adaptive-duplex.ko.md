# FP32 고정 가중치와 프레임 전송

`axon_duplex.prepare`는 한 배치의 모든 입력이 독립인 `X[batch,M,K] @ B[K,N]`에 사용한다. 출력은 호출자 소유의 `out[batch,M,N]`이다. 세 배열은 native FP32, C 연속, 정렬된 NumPy 배열이어야 한다. CPU 전용 wheel에는 정책과 검사 코드가 포함된다. 실제 실행에는 CUDA를 활성화한 네이티브 Python 빌드가 필요하다.

## 준비와 실행

```python
import numpy as np
import axon
import axon_duplex

rt = axon.Runtime(profile="off", memory_limit=128 << 20, cuda_ordinal=0)
frames = np.ones((8, 128, 128), dtype="f")
b = np.eye(128, dtype="f")
out = np.empty_like(frames)
plan = axon_duplex.prepare(
    rt, frames, b, out, app="display-v1", calls=128,
    budget_bytes=128 << 20, pinned_budget_bytes=64 << 20,
    mode="apply", root="/path/to/private/profiles",
)
for i in range(128):
    frames[:, 0, 0] = i
    ticket = plan.submit(frames, out=out)
    result = ticket.wait()
    assert result is out and result[0, 0, 0] == i
print(plan.reason, plan.diagnostics())
```

이 진입점의 기본값 `mode="off"`는 pinned 한 슬롯을 요청한다. 기존 `rt.prepare_gemm_pipeline` 및 기존 연쇄 연산의 장치 선택은 그대로다. `apply`는 준비할 때만 프로파일을 확인한다. 지정한 디렉터리가 없거나 적합한 규칙이 없으면 한 슬롯을 쓴다. 명시한 디렉터리는 본인 소유이며 권한이 0700이어야 한다. `rt`의 일반 프로파일 설정과 이 모듈의 명시적 `apply`는 독립적이다.

- 첫 준비는 `fresh`, 해당 Runtime에 CUDA 컨텍스트가 존재하는 새 계획은 `new_shape`로 구별한다. 프로세스 초기화 여부는 별도로 통제한다. 키에는 앱 식별자, 호출 수, 배치 형상과 stride, 입출력 소유권, 호스트 예약량과 한도, 장치 식별 토큰, 드라이버 및 라이브러리, CPU affinity, 연결 구조와 코드 해시가 들어간다. 가중치 값이나 배열 주소는 저장하지 않는다.
- 배치가 2개 이상이고 비동기 엔진이 2개 이상이며 두 슬롯의 장치·고정 호스트·작업 메모리가 들어가야 한다. 녹색 컨텍스트, mapped I/O, 실시간 또는 기한 지정 실행은 채택하지 않는다. 공유 호스트 예산이 없는 Runtime도 후보에서 제외한다. 통합 GPU에서는 페이지 단위로 올린 호스트 피크와 장치 페이로드의 합을 검사한다. 외부 배열·드라이버·타 프로세스 할당량에 대한 상한은 아니다.
- `axon_adaptive.publish_total`의 별도 훈련 및 최소 6개 독립 검증 쌍과 만료 검사가 필요하다. `pinned` 대비 `duplex`의 준비 포함 총시간이 **각 쌍에서 10% 이상 단축**되고 p99가 악화되지 않아야 한다. 일반 총시간 검증 규칙도 모두 적용한다. 검증자가 실제 유휴 기기, 세션 독립성, 결과 일치와 순서를 확인해야 한다. 호출 수는 첫 호출 포함 예상치다. 실행 중 재탐색하지 않는다.
- `plan.diagnostics()["transfer"]`가 실제 데이터 경로다. 사전 예약 중 추가 고정 메모리를 확보할 수 없으면 기존 네이티브 구현이 `staged`로 전환할 수 있다. 선택한 슬롯 수는 유지된다. 이미 제출한 배치의 실패는 그대로 전파한다. 이 래퍼에서 중복 제출하지 않는다.
- 배치 크기와 stride를 고정한다. 입력은 `submit`이 반환할 때까지 유지하고 출력은 `wait`까지 변경하지 않는다. 한 번에 미완료 티켓 하나만 허용한다. `ticket.discard()`는 완료를 기다리고 결과 공개를 생략한다. 완료 불명 상태는 기존 CUDA 파이프라인의 격리 규칙을 따른다. 실행 중 배치용 버퍼가 커지지 않는다. Python 티켓과 호출 객체 할당은 남는다.

## 가중치 일부가 바뀌는 경우

가중치가 고정된 위 규칙은 계속 변경되는 가중치에 적용할 수 없다. 명시적으로 준비한 일반 파이프라인에서만 직접 갱신한다.

```python
p = rt.prepare_gemm_pipeline(128, b, slots=1, budget_bytes=128 << 20,
                             pinned_budget_bytes=64 << 20)
p.reserve_async(8, transfer="pinned")
version = p.update_weights(np.array([2, 3], dtype="f"), offset=0, expected_version=1)
assert version == 2
p.submit(frames, out=out).wait()
print(p.diagnostics())
```

`offset`은 행 우선으로 펼친 B의 원소 단위다. C++은 `update_weights(expected_version, offset, std::span<const float>)` 순서다. 호출자가 변경 구간을 지정한다. 초기 복제 뒤에는 해당 구간만 기존 유휴 고정 슬롯을 통해 업로드한다. 각 조각의 완료를 확인한 후 슬롯을 다시 사용하고 마지막 확인 후 버전을 올린다. 완료 전 입력을 수정하면 안 된다. 미회수 티켓, 오래된 버전과 잘못된 범위는 쓰기 전에 거절한다. 전송 도중 실패하면 일부분만 적용됐을 수 있어 계획을 폐기한다. `weight_h2d_bytes`는 초기 B와 성공한 갱신의 누적 바이트이며, `h2d_bytes`, `d2h_bytes`, `queue_ns`는 마지막 완료 배치 값이다.

## 전용 시험 환경에서 확인

```sh
ctest --test-dir build-cuda -R '^cuda_pipeline_mock$' --output-on-failure
PYTHONPATH=build-cuda python3 -B tests/adaptive_duplex_test.py
```

위 두 시험은 호스트 모의 엔진과 합성 정책 입력을 쓴다. 아래 두 명령은 **사용 승인을 받은 전용 유휴 GPU**에서만 실행한다. CUDA 빌드와 Python 바인딩이 필요하다.

```sh
AXON_TEST_CUDA=1 PYTHONPATH=build-cuda python3 -B tests/python_cuda_batch_test.py
AXON_TEST_CUDA=1 PYTHONPATH=build-cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B tools/benchmark_adaptive_duplex.py --device 0 --batch 8 --size 128 --calls 128 > duplex.jsonl
```

실험은 한 쌍의 훈련, 여섯 쌍의 검증, 여섯 쌍의 실제 적용 확인을 순서별로 교대하며 각각 새 프로세스에서 측정한다. 한 쌍은 단일 pinned 기준과 실험 경로다. 검증 통과 시 임시 디렉터리에만 게시하고 마지막 여섯 쌍에서 실제 조회 비용까지 잰다. 미통과하면 적용 확인은 같은 단일 슬롯끼리의 비교가 된다. 영구 규칙은 설치하지 않는다.

원자료 `raw_ns`는 배치 제출부터 대기와 CPU 전체 출력 비교까지다. `total_ns`는 Runtime 생성 직전부터 마지막 비교까지며 입력 생성과 프로세스 시작은 제외한다. `process_ns`는 외부 프로세스 시간이다. `last`에는 마지막 큐 대기와 전송량이 들어간다. 모든 프레임의 대기 시간 분포나 물리적 동시 실행 여부는 별도로 추적해야 한다. 이 도구는 한 번의 GEMM 결과를 CPU가 소비하는 실험이다. 여러 연산의 중간값은 기존 장치 상주 그래프에서 처리하며 이 규칙은 그 경로를 바꾸지 않는다. 이 변경의 GPU 처리량과 p99 개선은 미측정이다.
