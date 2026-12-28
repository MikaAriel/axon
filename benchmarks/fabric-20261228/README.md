# Fabric 실측과 채택 판정

[구성 및 원복](../../docs/fabric.ko.md) · [장치와 빌드](environment.json) ·
[원자료 해시](SHA256SUMS) · [오프라인 검증](verify.py)

기준 `8c78637`, 성능 수집기·C++ 연산 소스 `5c7d7c9`, 변경 구간 시험과
입력 검증 강화 `f3248c8`. 전송·계산 기록은 앞선 수집기 버전에서 얻었다.
후속 버전에서 수집한 자료는 [delta](delta)다. 서로 다른 버전의 속도 차이를
측정한 시험은 없다. 기본 정책을 유지했다.

## 두 장비의 FP32 행 분할

Xeon w3-2423의 RTX PRO 4000 Blackwell과 ARM64 Spark GB10이 실제 계산을 맡았다.
각 장비의 GPU가 비어 있고 화면을 담당하지 않는지 확인하고 세션마다 작업자를
시작했다. 기존 인증 연결 2개로 제어기를 경유했다. 단일 장비 비교군도 같은
제어기에서 요청했다. 직접 연결된 노드 사이의 mTLS나 GPU RDMA 측정은 없다.

정수 범위의 FP32 난수 가중치 W와 입력 X로 W@X를 계산했다. 두 장비는 W의
서로 다른 절반을 저장하고 X를 각각 받는다. 결과는 행 순서대로 합친다.
각 세션에서 로컬 CPU 1·2·4개 작업자, Xeon OpenBLAS 단일 스레드 1·2·4개
작업자, 지원되는 GPU DMA·mapped·GDRCopy·Lt 요청을 비교했다.
24회 학습 표본의 0.8×p50 + 0.2×p99 + 준비/1000으로 각 장비·분할별 경로를
정했다. Lt 요청만으로 내부 알고리즘 사용은 확인할 수 없다. Spark에서는 외부
BLAS를 비교하지 않았다. 모든 가능한 벤더 설정을 망라한 최적값은 미확인이다.

- [calibration.csv](calibration.csv)는 전체·절반 각각의 훈련 결과와 별도 입력
  48회의 로컬 검증이다. 3세션의 전체 행 GPU 144건을 합친 로컬 p50은 GEMV에서
  Blackwell 63.24µs, GB10 21.86µs, GEMM에서 각각 140.39µs와 71.36µs다.
  가중치가 준비된 뒤의 장비 내부 시간이며 통신을 제외한다.
- [product.csv](product.csv)는 세션당 별도 입력 24세트와 무작위 6경로를 합친
  864건이다. 호출 시간에는 표준 입출력, 검사, 실행, 회신, ACK와 결합을 포함한다.
  작업자 시작, 초기 가중치와 계획 준비, 제어기의 기준값 생성과 최종 정답 비교는
  제외한다. 모든 결과 바이트를 FP64 기준에서 FP32로 바꾼 값과 대조했다.
  원자료에는 체크섬을 남겼다. 보관된 해시로 검산할 수 있는 범위는 입력 가중치와
  원격 응답이다. 로컬 반복마다 독립된 출력을 저장하지 않았다.
- [holdout.csv](holdout.csv)는 첫 세션의 0.8×p50 + 0.2×p99로 단일 장비와 분할
  경로의 종류를 따로 고르고 이후 두 세션에서 검사한 결과다. 장비 내부의 경로는
  각 세션에서 다시 보정한다. 아래 p99는 48건의 **최댓값**이다. 처리량은 직렬
  요청 수를 해당 경로의 호출 시간 합으로 나눴다. 최대 동시 처리량은 미측정이다.

| 연산 | 경로 | 단일 p50 / p99 ms | 2노드 p50 / p99 ms | 처리량 비 | 판정 |
|---|---|---|---|---:|---|
| 65536×16×1 | CPU | 15.22 / 20.10 | 14.88 / 18.40 | 1.028 | 목표 미달 |
| 65536×16×1 | GPU | 15.02 / 18.83 | 14.97 / 21.74 | 1.020 | 꼬리 지연 악화 |
| 2048×1024×64 | CPU | 24.61 / 39.44 | 25.08 / 50.16 | 0.990 | 꼬리 지연 악화 |
| 2048×1024×64 | GPU | 23.02 / 33.07 | 23.93 / 31.46 | 0.955 | 목표 미달 |

독립 검증에서 p99를 늘리지 않고 처리량 1.6배 또는 p50 20% 단축을 달성한
행은 없다. GPU GEMV에서 두 세션의 시작·가중치 적재·선택한 계획 준비와
48회 호출 시간을 합산하면 단일 2.432초, 분할 3.633초다. GEMM은 각각
2.991초, 4.254초다. 이 합은 순차 준비를 가정한 **추산**이다. 전체 탐색, 워밍업과
네트워크 세션의 최초 인증은 제외한다. 진정한 콜드 부팅 분포는 측정하지 않았다.

[planner.csv](planner.csv)는 별도 시나리오다. Spark가 자체 입력을 보유한 경우를
가정한다. 첫 세션의 수집 시각에서 유효한 링크 2개의 ping·큐와 4MiB 왕복에서
ping을 뺀 전송 시간을 합산했다. 두 차례 왕복과 행별 선형 비용을 가정하므로
예측치는 실제 p99가 아니다. 1·24·1000회 모두 원격 후보의 손익분기가 없었다.
후보에 한 행만 배정되는 경우도 있다. 제어기에서 측정한 50:50 결과를 이 후보에
적용하지 않았다. 별도 검증이 없어 C++ 선택 결과는 로컬이다. 4노드 분할은 단위
시험만 했다. 저장된 링크는 만료 후 재사용하지 않는다.

## 전송

[link.csv](link.csv)에는 세션당 424건, 장치당 3세션의 유효 응답 시간을 기록했다.
Tailscale 경로는 각 시험 양 끝에서 direct로 관측했다. 구간 전체의 패킷 경로나
물리 링크 단독 지연을 추적하지 않았다. 두 장비 모두 활성 NIC가 1GbE로 보고됐다.
4 MiB 전송의 유효 Gbit/s는 업로드·다운로드 순서다. 각 방향 12건이다.

| 장비 | ping p50 / p99 ms, 144건 | 4 MiB 유효 Gbit/s |
|---|---|---|
| Xeon | 4.950 / 10.261 | 0.543 / 0.543 |
| Spark | 6.164 / 11.284 | 0.450 / 0.283 |

window=4는 같은 시각에 도착한 4건을 직렬 처리한다. queue는 해당 그룹에서 앞선
호출을 기다린 시간이다. NIC 하드웨어 큐 지연은 미측정이다. [staged.csv](staged.csv)의
1,584건은 동일한 내용의 호스트 전송과 장치 → 고정 호스트 → 제어기 → 고정 호스트
→ 장치 경로를 비교했다. 두 번째 장치에서 D2H 전체 검산도 포함했다.
4MiB에서 Blackwell → GB10은 호스트 132.17ms, 장치 경유 129.14ms,
역방향은 각각 144.09ms와 136.45ms였다. 각 36건의 중앙값이며 전송 바이트는
제어기 양쪽에서 두 번 발생한다. 동일 패턴 반복과 네트워크 변동이 있어 장치
경유 자체가 더 빠르다는 결론을 내리지 않는다.

[nccl.csv](nccl.csv)는 같은 서버의 Blackwell과 A4000 사이에서 양방향을 동시에
처리한 3세션, 432쌍이다. 외부 네트워크를 사용하지 않았다. 명시적인 고정 메모리
복사와 NCCL의 완료를 비교하고 양쪽 출력을 매번 대조했다. 하드웨어 상호 접근
가능 여부는 양방향 0이었다. NCCL 내부 전송 종류는 미확인이다.

| 방향당 크기 | 고정 경유 p50 / p99 µs | NCCL p50 / p99 µs | NCCL 승 / 144 |
|---|---|---|---:|
| 4 KiB | 16.36 / 26.14 | 24.78 / 88.09 | 2 |
| 256 KiB | 52.05 / 58.19 | 65.88 / 74.33 | 0 |
| 4 MiB | 689.80 / 740.05 | 709.35 / 739.30 | 14 |

별도 4KiB NCCL 교환·FP32 합산, Spark UCX 호스트 자체 전송 3회를 확인했다.
[delta](delta)의 각 1MiB 객체에서 4B·4KiB·128KiB를 갱신했다. GPU별 H2D 합은
135,172B다. 검산용 D2H는 3MiB다. 이전 버전과 손상된 본문은 보내고 거절을
확인했다. 실패 시험의 전송량도 따로 남겼다.

## 재현

저장소 최상위에서 [빌드](../../docs/fabric.ko.md) 후 실행한다. NumPy를 설치한
격리 환경에서 `--reference`를 사용하면 응답 체크섬을 다시 계산한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B benchmarks/fabric-20261228/verify.py \
  --reference --planner build-fabric/axon_fabric_planner_test
```

새 실기기 시험은 별도의 승인된 유휴 장비에서만 가능하다. 아래 변수에는 이미
인증된 표준 입출력 명령을 넣는다. PROBE는 상대의 `python3 -B tools/fabric_profiler.py`
실행 명령으로 끝나며 `--serve`를 전달한다. GPU 작업자는 대상 GPU 하나만 보이는
환경에서 `axon_fabric_worker --gpu`를 실행하고 다른 작업자가 나타나면 중단하도록
준비했다. 결과는 새 디렉터리에 저장한다.

```bash
set -euo pipefail
mkdir -p capture/{link,product,staged,delta,nccl}
for s in 1 2 3; do
  for n in xeon spark; do
    probe=PROBE_${n}
    python3 -B tools/fabric_profiler.py --trusted --worker "${!probe}" --session "$s" \
      | gzip -n > "capture/link/$n-$s.json.gz"
  done
  for k in 0 1 stage; do
    sub=product
    if [ "$k" = stage ]; then sub=staged; fi
    python3 -B tools/benchmark_fabric.py --trusted --xeon "$XEON" --spark "$SPARK" \
      --case "$k" --session "$s" | gzip -n > "capture/$sub/$k-$s.json.gz"
  done
done
python3 -B tools/check_fabric_delta.py --trusted --worker "$XEON" > capture/delta/blackwell.json
python3 -B tools/check_fabric_delta.py --trusted --worker "$SPARK" > capture/delta/gb10.json
python3 -B tools/plan_fabric.py capture
python3 -B tools/plan_fabric.py capture --planner build-fabric/axon_fabric_planner_test
```

[단일 서버 NCCL 시험](../../docs/fabric-vendor.ko.md)과 [LLM 절차](../../docs/fabric-llama.ko.md)는
별도다. 이번에는 동일한 체크포인트와 런타임을 확보하지 못했다. 기존 llama.cpp
단독 기록 12건은 형식 확인용이다. 독립 모델 요청, 계층 분할, KV 이동, TTFT,
토큰 지연과 모델 처리량은 미측정이다. NIXL은 SDK 대역으로만 검사했다.
노드 간 NCCL·UCX·GPUDirect RDMA, 10GbE·56Gbps IB와 새 mTLS 실측도 없다.
[이전 VM 시험](../transport-rt.ko.md)의 4MiB mTLS p99 29.715 → 76.035ms는
채널과 동시 요청을 함께 1개에서 8개로 늘린 결과다. 본 환경의 기준으로 쓰지 않았다.
