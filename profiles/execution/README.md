# CUDA 그래프 실행 정책

[측정 파일](../../benchmarks/execution/) · [검토 도구](../../tools/execution_profile.py) · [실행 도우미](../../python/axon_execution.py) · [통합 조회](../../tools/profile_catalog.py)

이 디렉터리는 검토를 거친 `axon.execution-policy.v1` 파일을 보관한다. 실행 시 자동으로 디렉터리를 탐색하지 않는다. 로컬 정책은 측정한 부팅에서만 유효하며 공유 디렉터리 밖에 저장한다.

## 검토와 재현

한 측정 파일은 같은 부팅에서 6개 블록을 수집한다. 각 블록은 Python 기본 실행, 노드별 대기, 마지막 한 번 대기, CUDA 그래프 재생을 각각 새 프로세스에서 측정한다. Python 기본 실행도 같은 GPU를 쓴다. 로컬 정책은 한 측정 파일에서 만든다. 도구는 기존 파일을 덮어쓰지 않는다.

```bash
work=$(mktemp -d)
python3 tools/execution_profile.py check "$run"
python3 tools/execution_profile.py review --local --policy "$work/local.json" "$run"
python3 tools/execution_profile.py verify --local --policy "$work/local.json" "$run"
```

공유 정책은 서로 다른 부팅 세 번 이상의 측정 파일과 별도 확인 파일이 필요하다. 확인 파일은 앞선 부팅 중 하나에서 새 프로세스들로 수집해도 된다. 네 파일의 대상·장치·환경·빌드·측정기·호출 조건과 추천 결과가 일치해야 한다. 검토와 검증에 같은 순서로 원자료를 넘긴다. `winner`가 `null`이면 추천이 보류된 상태다.

```bash
policy=profiles/execution/board-a.json
python3 tools/execution_profile.py review --policy "$policy" --confirm "$confirm" "$a" "$b" "$c"
python3 tools/execution_profile.py verify --policy "$policy" --confirm "$confirm" "$a" "$b" "$c"
```

## 선택 기준과 원복

- 조건당 호출 1,000회 이상이 필요하다. 1·10·100회 측정 파일은 진단용이다.
- 후보는 6쌍 중 5쌍 이상에서 더 빠르고 준비 포함 총시간 중앙값이 10% 이상 짧아야 한다. 블록별 p99의 중앙값 악화는 5% 이내여야 하고 1ms 초과 건수의 합은 증가할 수 없다.
- 그래프 재생은 고정 주소와 실제 캡처·재생 횟수를 검증한다. Python 기본 경로와 가장 빠른 적격 비재생 경로 양쪽을 통과해야 한다.
- CPU 사용 시간은 호출 스레드 전체, 고정 및 장치 메모리는 각각 최대 사용량으로 비교한다. 한 블록이라도 지정한 예산을 넘으면 적용하지 않는다.
- 검증 직후의 정책을 읽고 현재 장비에서 독립적으로 만든 키를 전달한다. 지문은 파일 변경을 탐지한다. 배포 전 신뢰할 수 있는 원자료에서 `verify`로 판정을 재생성해야 한다.

```python
import axon_execution

decision = axon_execution.select(
    current_key, checked_policy, mode="shadow", boot_token=current_boot_sha256,
    pinned_bytes=64 << 20, device_bytes=256 << 20,
)
if decision["applied"]:
    graph_mode = decision["proposal"]
```

기본 `off`는 조회를 생략한다. `shadow`는 제안과 사유만 반환한다. `apply`일 때만 호출자가 새 그래프의 모드를 바꿀 수 있다. 기존 계획은 완료까지 유지한다. 원복하려면 원래 옵션과 `off`로 새 계획을 준비한다. Python 도우미가 장치를 바꾸거나 측정기를 자동 실행하지 않는다.
