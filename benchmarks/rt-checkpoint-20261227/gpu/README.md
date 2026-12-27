# 일반 Linux에서 CUDA 작업자 결과 회수 비교

2026-12-27 UTC · [집계표](summary.csv) · [장치 정보](raw/devices.json) · [원자료](raw/) · [Debian RT 모의 작업자 비교](../README.md) · [시험 명세](../../../docs/rt-followup.ko.md)

주기 시작 후 300µs에 한 번 더 확인하면 5장 모두 결과 소비 시각이 앞당겨졌다. 10만 주기당 필수 누락은 합계 448건에서 241건으로 줄었지만 A4000 두 장에서는 늘었다. 기본 경로를 유지하고 실제 부하에서 추가 확인의 효과를 판단한다.

| GPU | 생산자 / 작업자 CPU | 결과 나이 p50 (µs) | 결과 나이 p99 (µs) | 필수 누락 / 20,000 | 생산자 CPU 시간 비율 (%) |
|---|---:|---:|---:|---:|---:|
| Tesla V100 | 11 / 12 | 1,000.52 → 367.39 | 1,452.73 → 752.16 | 315 → 140 | 5.57 → 6.34 |
| GB10 | 19 / 18 | 1,000.09 → 352.07 | 1,000.54 → 1,000.20 | 40 → 7 | 5.07 → 5.24 |
| RTX A4000 #0 | 3 / 1 | 1,000.91 → 356.69 | 1,001.96 → 359.44 | 19 → 20 | 5.07 → 5.64 |
| RTX PRO 4000 Blackwell | 2 / 5 | 1,000.91 → 357.38 | 1,001.30 → 358.77 | 55 → 35 | 5.82 → 5.68 |
| RTX A4000 #2 | 4 / 0 | 1,000.93 → 358.84 | 1,001.29 → 359.83 | 19 → 39 | 5.28 → 5.89 |

각 셀은 기본 회수 → 300µs 중간 회수다. 예정 시각부터 실제 소비까지의 나이는 유효한 응답에 대해서만 집계하며 기한을 넘긴 응답도 포함한다. 분위수는 각 방식의 두 블록별 분위수의 중앙값이다. 생산자 CPU 시간 비율은 해당 스레드의 CPU 시간을 예정 시간으로 나눴다. GPU 커널 실행 시간은 따로 측정하지 않았다.

## 검증 범위

- GPU 5장이 병렬로 동작했다. 각 장치에서 10,000주기씩 기본·중간·중간·기본 순으로 실행했다. A4000 두 장과 Blackwell은 같은 시스템을 사용했다. 운영체제에 보이는 CPU와 SMT 형제는 겹치지 않게 배치했다. V100에서는 가상화가 감지됐고 호스트 물리 코어 배치는 확인하지 못했다.
- 일반 우선순위의 생산자가 내장 FP32 16×16 행렬곱을 수행한 후 슬롯 2개를 통해 일반 우선순위의 작업자에게 요청했다. 작업자는 준비된 CUDA 행렬곱으로 입력을 두 배로 계산했다. 매번 출력 256개를 검사했다. 예정 200,000건 중 199,607건을 수락했고 81건은 실행 전 만료됐다. 나머지 199,526건의 계산과 요청 일치 검사가 통과했다. 생산자 C++ `new`와 주요 페이지 폴트는 0건이었다. V100 기본 회수에서 경미한 페이지 폴트 2건이 발생했다.
- CPU 계산과 제출은 1ms 이내, 같은 요청의 결과 소비는 2ms 이내에 모두 끝나야 한다. 마감과 같은 시각은 지연으로 처리한다. 중간 확인으로 신선한 결과 97,808건을 회수했고 다음 주기 가드에 진입해 중간 확인을 81회 생략했다. A4000 #2의 누락 증가에는 건너뛴 주기 증가가 포함된다(8 → 28건).
- 장치별 짧은 진단이며 매 실행의 부하 변동을 통제하지 못했다. PREEMPT_RT와 GPU를 결합한 장기 시험은 별도로 필요하다. 모든 장치에 필수 누락이 남아 있어 엄격 검증을 통과하지 않는다.

## 재현

저장소 루트에서 다음 명령으로 GPU 없이 저장된 해시, 장치별 실행 순서, 프로토콜, 계수와 집계표를 검증한다.

```sh
python3 -B benchmarks/rt-checkpoint-20261227/gpu/verify.py
```

한 장치의 재측정 예시다. CPU 번호와 장치 번호를 현장에 맞추고 여러 장을 동시에 측정할 때는 장치별로 다른 CPU 쌍을 사용한다. 장치 정보 파일은 실행 당시 선택한 GPU UUID의 SHA-256과 해당 실행의 지문을 연결한다.

```bash
set -euo pipefail
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_CUDA=ON
cmake --build build --target axon_rt_followup_bench
p=3
w=1
gpu=0
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
out=$(mktemp -d)
echo "$out"
i=0
for offset in 0 300 300 0; do
  i=$((i+1))
  taskset -c "$p,$w" python3 -B tools/rt_followup.py run \
    --bench build/axon_rt_followup_bench --cpus "$p" --worker-cpu "$w" \
    --iterations 10000 --required --cuda 0 --collect-us "$offset" --output "$out/$i.json"
  python3 -B tools/rt_followup.py check "$out/$i.json" --require-joint --require-cuda
done
```
