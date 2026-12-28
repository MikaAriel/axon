# Adaptive Workload Profiler 측정 기록

2026-12-28. 기준 커밋 `82561b6`, 계측과 선택기 `a3b3474`, Python 미표본 호출의 비용 절감 `366a645`.
GPU 계측은 개발 중 별도 실행 파일로 진행했다. 경로 교대 시험 뒤 `--single`을 추가해 새 프로세스 시험을 진행했다.
최종 Python 변경은 GPU 엔진과 C++ 앱에 영향을 주지 않는다. 최종 커밋 전체를 GPU에서 재빌드한 시험은 수행하지 않았다.
공개 기본 설정에 이 자료를 자동 적용하지 않는다.

## 결과 요약

[독립 프로세스 결과](fresh.csv)의 준비 후 FP32 한 호출, 단위 µs. 합계는 아래에 정의한 초기화와
513회 호출의 합, 단위 ms. 표의 화살표는 기준에서 선택 경로로 바뀔 때의 차이다.
기준은 GPU가 있는 세 환경에서는 호스트 입출력 DMA, CPU 환경에서는 기존 CPU 경로다.
단일 GPU 최적 공급자 또는 NumPy와의 비교로 해석할 수 없다.

|환경|입력|선택|p50|p99|준비 포함 합계|
|---|---|---|---:|---:|---:|
|Xeon E5-2696 v4|소형|CPU 유지|2.43 → 2.43|5.22 → 4.75|2.85 → 2.74|
|동일 CPU|대형|CPU 유지|427.66 → 426.16|717.20 → 689.40|228.21 → 226.05|
|동일 CPU|혼합|CPU 유지|91.92 → 91.84|123.66 → 129.03|50.52 → 50.55|
|A4000|소형|CPU|15.98 → 1.42|19.34 → 1.85|301.49 → 1.56|
|A4000|대형|행 분할|240.32 → 138.46|258.24 → 152.41|415.81 → 364.67|
|A4000|혼합|GDR|42.89 → 36.77|48.36 → 41.30|301.14 → 313.69|
|RTX PRO 4000 Blackwell|소형|CPU|15.56 → 1.52|18.96 → 1.86|709.39 → 1.57|
|동일 Blackwell|대형|GDR|197.37 → 115.47|219.29 → 129.42|776.41 → 710.23|
|동일 Blackwell|혼합|GDR|37.00 → 31.66|42.00 → 36.22|775.75 → 772.57|
|GB10|소형|CPU|12.10 → 1.15|13.01 → 1.18|365.63 → 1.05|
|GB10|대형|mapped|67.74 → 31.12|97.65 → 39.26|395.10 → 377.53|
|GB10|혼합|mapped|30.66 → 20.32|32.43 → 21.58|377.79 → 375.99|

- CPU로 돌린 소형 입력에서는 CUDA 초기화 자체를 피했다. 이미 초기화한 서비스에 합계 차이를 적용할 수 없다.
- 9개 GPU 환경 조건 중 준비 후 p50·p99는 9개, 합계 중앙값은 8개가 개선됐다.
  A4000 혼합 합계는 약 4.2% 증가했다. 짝별 합계 비율의 중앙값은 1.045다.
  여섯 쌍 모두 합계가 줄어든 조건은 5개다. 같은 CPU 경로 재실행에서 보이는 변동은 성능 개선으로 세지 않았다.
- [경로별 교대 비교](warm.csv)에서 선택한 경로는 GPU 9개 조건 중 8개에서
  검증용 세션의 후보별 p99가 가장 낮았다. Blackwell 대형에서는 행 분할이 더 낮았다.
  고정 버퍼 DMA에서 GDR로 바뀌는 효과와 일반 호스트 버퍼를 고정 버퍼로 바꾸는 효과를 구분한다.
  예를 들어 A4000 대형에서 고정 버퍼 p99는 129.40µs, 분할 재실행은 124.06µs였다.
- [전송표](links.csv)의 비기준 102개 조건 중 31개에서만 재사용 p50과 p99가 세 번 모두 pinned보다 낮았다.
  [CUPTI](activity.csv)에서는 세 장치의 API 55건, 커널 5건, 장치별 입력 1,024B와 출력 2,048B를 대조했다.
  각 장치의 진단 호출은 한 번이었다. GPU 내부의 연산·복사 시간 분포는 미측정이다.

## 시험 설계

1. [장치 스냅숏](device/)에는 측정 전 링크 폭·속도와 최대치, CPU 및 빌드 정보, 해시 처리한 장치 키를 기록했다.
   유휴 상태의 PCIe 링크 속도는 부하 중 속도와 다를 수 있다. GB10의 BAR1·VRAM 여유량과 NUMA 노드는 미확인이다.
   A4000과 Blackwell은 동일 Xeon w3-2423에서 서로 다른 시간에 사용했다.
   CPU 마스크는 로컬 x86 10–13, 두 외장 GPU 2–5, ARM64 GB10 16–19였다.
   Python wheel은 CPU 10에 고정했다. OMP·OpenBLAS·MKL은 한 스레드로 제한했다.
   CPU는 AXON 내장 커널, GPU는 기존 CUDA 엔진이다. x86의 CUDA 헤더는 12.6, 드라이버 API 13.5,
   GB10은 13.0과 13.0이었다. OS 부팅 간 검증이나 전용 물리 코어 보장은 없다.
2. [앱](../../tests/adaptive_bench.cpp)은 4개 합성 입력에서 프레임 하나를 복사하고,
   W @ X를 실행하고 CPU에서 64개마다 한 원소를 더한다. 결과 전체는 매번 시간 측정 밖에서
   독립 스칼라 참조와 비교했다. 작은 정수 입력이라 FP32에서 합이 정확하다. 일반 극값 오차 시험은 이 자료의 범위 밖이다.
   `small`은 512×16×1, `large`는 2048×32×128, `mixed`는 2048×64×8 뒤에
   CPU 8×2048×8이 이어진다. 대형 출력은 1 MiB다. 세션마다 입력이 같아 성능의 독립 재측정에 해당한다.
3. [교대 시험](workloads/)은 각 환경에서 5개 프로세스를 사용했다. 세션 1에서 제안하고
   세션 2에서 같은 경로를 검증해 임시 전용 디렉터리에 저장한 뒤 다시 읽었다.
   [결정표](decisions.json)는 소형, 대형, 혼합 순이며 각 행은 기준·제안·검증 후 선택·키다.
   세션 3–5는 미리 고정한 결정을 별도 실행군으로 재실행했다. 관찰군은 기준 계획을 공유했다.
   프로세스마다 후보별 512회, 16회 블록의 순서를 섞었다. 모든 실행군을 합쳐 179,712회다.
   제안 점수는 준비와 최초 1회 비용, 512회 기준 p99를 사용한다. 교대 시험은 엔진을 공유하고
   DMA를 먼저 준비해 GPU 초기화 비용이 편중될 수 있다. 이 시험의 경로별 준비값으로 최초 사용 속도를 비교하지 않는다.
4. [별도 프로세스 시험](fresh/)은 환경 4개 × 입력 3개 × 모드 3개 × 6쌍으로 총 216개다.
   각 쌍에서 baseline, observe, apply의 순서를 바꿔 여섯 순열을 모두 사용했다.
   `apply`는 앞서 확정한 CLI 경로만 생성했다. `baseline`은 수집 스레드를 만들지 않았다.
   초기화·계획 준비·관찰기 시작·첫 실행·512회 반복·종료 시간의 합을 프로세스별로 계산했다.
   프로세스 기동, 원자료 생성·검증, 파일 출력, 정책 파일 조회는 합계에서 제외했다.
   p50과 p99는 준비 후 6×512개 표본을 합친 최근접 순위, 합계는 세션별 값의 하위 중앙값이다.
   동일 바이너리에서 관찰을 켜고 껐다. 계측 기능을 제외한 별도 빌드와 비교하지 않았다.
5. 실행별 마감 기준 1ms는 분석용이다. 별도 프로세스 반복에서 CPU 대형 기준 4회가 초과했다.
   큐 대기는 동기 호출이라 0으로 지정했다. [경로별 표](warm.csv)의 host·pinned·device_bytes는
   계획의 관리 메모리다. pinned는 host에 포함된다. 프로세스 전체 RSS·드라이버·CUDA 컨텍스트 사용량은 미측정이다.
   H2D는 GDR을 포함하고 mapped는 논리 접근량이다. `gpu_interval`과 `overlap_lower`는 별도 진단이고
   GPU 구간에는 전송도 포함된다. 시간 필드는 ns, 크기는 바이트다. 단일 부팅 실측으로 RT 보장을 하지 않는다.

## 관찰 오버헤드

관찰 주기는 31이다. 비동기 C++에서 관찰한 90,208개 연산 중 표본 2,964개를 기록했고 링 누락은 0이었다.
전체 그래프는 별도 비표본 호출로 검증했다. 각 세션의 관찰/기준 비율을 짝지었다.
`*_ratio`는 비율 6개의 중앙값, `*_lo`와 `*_hi`는 최솟값과 최댓값이다.
세션 쌍이 독립이고 같은 분포에서 나왔을 때 중앙값에 대한 분포 무관 96.875% 구간이다.
같은 장비의 연속 부하, CPU 주파수, OS 스케줄링 때문에 독립성이 약해질 수 있다.
12개 조건에서 p50 비율 중앙값이 1.01 이하인 경우는 10개, 구간 상한까지 만족한 경우는 3개다.
p99는 각각 5개와 2개다. 따라서 1% 이하라는 일반 목표는 충족하지 못했다.

[설치 wheel](wheel.csv)은 별도 CPU 실험이다. CPython 3.12.3, NumPy 2.5.5,
같은 소형 FP32 고정 계획과 입력 복사, 결과 양 끝 두 원소 소비를 포함했다.
프로세스 6개마다 512회씩 세 군을 무작위 교대했다. 훈련·검증 128회씩에서 채택된 대안은
두 빌드 모두 0개였다. 최종 apply는 기존 prepared를 유지했고 준비시간 중앙값은 약 430µs로
기준 36µs보다 길었다. 프로파일 조회까지 포함한 값이다.
관찰 p50 비율 중앙값은 초기 1.0332에서 후속 1.0192로 낮아졌다.
후속 구간은 1.0149–1.0249, p99 중앙값은 1.1621, 구간은 0.7632–2.2778이었다.
두 빌드는 같은 시간대의 교차 실험이 아니다. 기능이 꺼진 호출에는 관찰 래퍼가 없다.

|CPU wheel|SHA-256|
|---|---|
|초기 `wheel`| `ea89a787b1866ccf849e4e9f26d895ecfa326ebf25ac590acba9b2c9515d0d59` |
|후속 `wheel-sampled`| `e96f89e0ceb4fcb9f52682d885b482f787df4d268ea3b50999d7406de4c5cddc` |

## 재검증 및 시험 실행

저장된 JSON·JSONL 72개는 SHA-256과 대조한다. 표 6개와 개별 시간 CSV를 재생성한다.
기록된 검증 횟수와 필드의 일관성을 검사할 수 있으며 원래 장치의 계산을 다시 수행하지 않는다.

```bash
cd benchmarks/adaptive-20261228
python3 -B verify.py
python3 -B export_csv.py > /path/to/measurements.csv
```

개별 CSV는 헤더 외 356,688행이며 합성 앱, 최초 실행, 전송, wheel 훈련·반복 시간 등 서로 다른 단위를 구분한다.
SHA-256은 `1e2e809d09d4a833969613b97f2fb180f04594269a981727a87e2d2936cf95d8`이다.

저장소 최상위에서 다음 명령으로 CPU 시험을 재현한다.

```bash
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=ON -DAXON_WITH_ADAPTIVE=ON \
  -DAXON_WITH_CUDA=OFF -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF -DAXON_WITH_TBB=OFF
cmake --build build -j2 --target axon_adaptive_bench axon_adaptive_replay axon_workload_trace_test
python3 -B benchmarks/adaptive-20261228/verify.py --selector build/axon_adaptive_replay
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 1 2; do build/axon_adaptive_bench --cpu "$s" > "workload-cpu-$s.jsonl"; done
for s in 3 4 5; do build/axon_adaptive_bench --cpu "$s" cpu cpu cpu > "workload-cpu-$s.jsonl"; done
build/axon_adaptive_bench --cpu 1 --single small baseline cpu
# After installing the matching wheel in an isolated virtual environment
python -I -B tools/benchmark_adaptive_python.py 1
```

GPU 재현은 권한이 확인된 전용 유휴 장치에서만 수행한다.
[장치와 전송](../../docs/adaptive-workload.ko.md) 및 [CUPTI](../../docs/adaptive-activity.ko.md)의 설정을 참조한다.
GPU 빌드는 위 CPU 옵션 중 CUDA를 ON으로 바꾸고 `AXON_WITH_CUDA_OPS`, `AXON_WITH_PCIE`를 켠다.
`--gpu`는 기존 DMA와 허용된 mapped 경로를 사용한다. `--gpu-bar`는 GDRCopy 지원 빌드와
해당 장치의 매핑·예산 확인이 필요하다. 실제 경로가 다르면 시험을 중단한다.
세션 1·2 후 `python3 tools/analyze_adaptive.py benchmarks/adaptive-20261228 --decisions`로
보존된 장비별 결정 과정을 재실행할 수 있다. 다른 장비에 이 결정표를 복사해 적용하지 않는다.
새 시험에서는 장치별 측정값으로 다시 검증한 경로 3개를 소형·대형·혼합 순으로 전달한다.
별도 시험 형식은 `--gpu SESSION --single CASE MODE ROUTE`이다. 각 입력별로 세 모드의 여섯 순열을 사용한다.
