# AXON 실행 시간과 기한 검증 · 2026-12-27

Raspberry Pi Zero W에서 FP32 32³ 행렬곱을 직접 실행한 중앙값은 653µs에서 118µs로 줄었다. 같은 보드에서 1ms 간격으로 작업을 예약하면 10,000회 중 282회 기한을 넘겼다. 이 자료에서는 **연산 시간, 요청 응답 시간, 주기 기한**을 따로 집계한다. 장치마다 한 번 부팅한 상태에서 측정했다.

## Raspberry Pi Zero W

ARM1176 단일 코어, ARMv6 hard-float, VFP, Raspberry Pi OS 13, Linux 6.18.65+rpt-rpi-v6. GCC 13.3으로 교차 빌드했으며 보드에서 실행했다. Release 빌드에 `-march=armv6 -marm -mtune=arm1176jzf-s -mfloat-abi=hard -mfpu=vfp`를 사용했다. 외부 수치 제공자와 TBB는 껐다. [스칼라 후보 측정](pi-before-scalar.csv)을 거쳐 [ARMv6 선택 옵션](../../docs/numeric-kernels.ko.md#gemv와-gemm)을 켰다. 기본 빌드에서는 꺼져 있다.

[행렬곱 측정표](device.csv)의 각 조건은 5회 × 120개 요청이다. 아래 단위는 µs이며 준비와 첫 요청 이후의 p50이다. 고정 풀은 동시 요청 1개, 큐 길이 1이다. 기존 빌드를 먼저 실행한 다음 후보 빌드를 실행했다. 전체 빌드가 바뀌었고 부팅과 순서를 교차한 실험은 수행하지 않았다.

| 크기 | FP32 직접 기존 → 후보 | FP64 직접 기존 → 후보 | FP32 고정 풀 기존 → 후보 |
|---|---:|---:|---:|
| 16³ | 88 → 20 | 93 → 22 | 295 → 218 |
| 32³ | 653 → 118 | 744 → 169 | 911 → 367 |
| 64³ | 5,465 → 1,081 | 8,201 → 2,040 | 5,826 → 1,412 |

- FP64 16³의 고정 풀 p99는 405µs에서 917µs로 늘었고 1ms 초과는 1건에서 6건으로 늘었다. FP32 64³은 직접 실행해도 후보의 600건 모두 1ms를 넘겼다.
- FP32 32³ 후보의 고정 풀 사용량 최고치는 AXON 관리 범위에서 9,989바이트였다. 준비 시간 중앙값은 7.52ms였다. 프로세스 전체 메모리와 공급자 내부 할당은 관리 범위 밖이다.
- [최종 프로파일 16³](../devices/raspberry-pi-zero-w/20261227T082817Z.json), [32³](../devices/raspberry-pi-zero-w/20261227T082823Z.json), [64³](../devices/raspberry-pi-zero-w/20261227T082831Z.json)는 C++ 비용 판정까지 포함한 빌드의 별도 기록이다. 크기별 7,800건, 합계 23,400건이다. 직접 실행 p50은 각각 20µs, 119µs, 1,092µs였다. 32³의 고정 풀 깊이 1·큐 1은 p50 367µs, p99 2,377µs였다. 세 파일은 같은 부팅에서 수집돼 별도 부팅 3회 이상을 요구하는 [공유 추천 규칙](../../docs/device-profiles.ko.md)에 등록하지 않았다.

## 1kHz 주기와 통신

[주기별 집계](periodic.csv)에는 건너뛴 주기, 제출 전 만료, 실행 전 만료, 완료 지연, 연속 실패가 들어 있다. 분모는 전체 예정량이다. FP32 행렬곱을 1ms 간격으로 실행했다. 추가 부하가 없을 때 Pi의 16³·32³·64³ 직접 실행은 각 10,000회 중 315·282·10,000회를 놓쳤다. 100µs 앞서 일어나도록 지정한 별도 실행에서는 16³·32³이 각각 119·69회를 놓쳤다.

Debian PREEMPT_RT 게스트에서는 제출 스레드를 vCPU 2에, 슬롯 경로의 작업자를 vCPU 3에 고정했다. 두 경로에서 크기별 10,000회씩 총 60,000회 모두 기한 내에 완료됐다. FIFO와 메모리 잠금은 사용하지 않았다. 호스트의 물리 코어 배치는 확인하지 못했다.

아래는 32³ 직접 실행을 별도로 5,000회씩 예약한 결과다. [부하 도구](loads.py)는 제출 코어에서 0.5ms 동안 16KiB 버퍼 뒤집기 또는 512바이트 루프백 UDP 송수신을 반복한 뒤 1.5ms 대기한다. 두 작업을 동시에 실행하는 조건도 측정했다. 실측 부하율은 스케줄러에 따라 달라진다.

| 추가 작업 | Pi 누락 | Pi 최장 연속 누락 | Debian RT 누락 |
|---|---:|---:|---:|
| 없음 | 38 | 4 | 0 |
| 메모리 | 369 | 10 | 0 |
| UDP | 178 | 6 | 1 |
| 메모리와 UDP | 1,247 | 41 | 2 |

[Pi 온도 센서](pi/sensor.json)는 63회 예열 뒤 실제 센서 읽기 200회를 측정했다. 매 응답의 64점 실수 FFT 진폭과 직류 제외 피크를 호스트 NumPy로 검산했다. 센서 읽기 p50은 0.911ms, 창 갱신부터 피크 계산까지 0.457ms, SSH 왕복 12.625ms였다. 왕복 p99는 47.158ms였다. 이 [요청·응답 시험](../../docs/sensor.ko.md)에서는 응답 후 다음 요청을 보낸다.

## Python 신호 처리

Pi에서 CPython 3.13.5와 NumPy 2.2.4를 사용했다. 1,024점 3채널 합성 입력 복사, 가중합, RFFT, 진폭과 피크 계산을 6라운드 × 100프레임씩 측정했다. 그래프는 가중합과 RFFT 사이에 같은 풀 블록을 재사용한다. 입력 복사와 후처리는 세 경로 모두 포함한다. 4개 블록을 준비한 뒤 풀 확장은 없었다. Python과 NumPy의 모든 내부 할당까지 검사한 결과는 아니다.

| 정밀도 | NumPy p50 / p99 | AXON 개별 계획 p50 / p99 | AXON 그래프 p50 / p99 |
|---|---:|---:|---:|
| [FP32](pi/frame-32.json) | 1.762 / 3.230ms | 0.862 / 1.146ms | 0.853 / 3.057ms |
| [FP64](pi/frame-64.json) | 1.782 / 15.298ms | 1.155 / 2.036ms | 1.146 / 12.119ms |

FP32 그래프는 NumPy 대비 p50 기준 2.07배, 개별 계획 대비 약 1% 빨랐다. 개별 계획의 p99는 그래프보다 짧았다. FP32 그래프 준비는 1.304ms였고 첫 프레임은 0.987ms였다. 공통 풀 준비 시간은 별도다. 첫 프레임 기록을 추가하기 전 [FP32](pi/signal-32.json)와 [FP64](pi/signal-64.json) 예비 실행도 보존했다. 예비 FP32 그래프 p99는 1.143ms로, 반복 측정 간 차이가 크다.

## 배치와 CPU 커널

- [배치 검사](../../docs/execution.ko.md)에 비트맵과 주소 인덱스를 적용했다. [KVM 비교](kvm-batch-summary.json)에서 섞인 4,096건과 4,097건은 기존 대비 각각 139.04배와 137.06배 빨랐다. CPU 11, A/A 2쌍과 A/B·B/A 4쌍, 각 5회다. 독립 부팅이 부족해 자동 판정은 `inconclusive`다. Pi의 후보 빌드는 3개 시드별 9회 중앙값을 다시 집계했을 때 4,095·4,096·4,097건이 23.438·23.379·23.553ms였다.
- [GEMV 교차 비교](gemv.csv)는 같은 버퍼와 정수 입력에서 두 빌드를 번갈아 40쌍씩, 묶음당 256회 호출했다. 결과 확인은 묶음 직후 수행했다. x86 KVM의 1,024행 FP32 K=32는 22.24µs에서 3.66µs로 줄었다. DGX Spark의 NEON K=2·3·4는 쌍별 시간비 중앙값으로 1.17·1.10·1.11배였다. 수동 어셈블리는 추가하지 않았다.
- [Xeon w3-2423 카운터](xeon/counter-summary.csv)는 논리 CPU 3에서 사용자 스레드 이벤트를 두 개씩 묶어 측정했다. 총 96그룹의 192개 이벤트가 모두 실행 시간 비율 1이었다. FP64 127³·128³·129³의 L1D 읽기 미스 비율은 2.85·24.56·3.71%였다. [B 행 간격 실험](stride/README.md)에서 128³ AUTO의 간격을 136으로 미리 맞추면 1.71% 빨랐고 호출마다 복사하면 1.78% 느렸다. 이 후속 실험에서는 카운터를 수집하지 않았으며 앞선 128³ 지연 증가가 재현되지 않았다. 자동 패딩은 적용하지 않았다. Pi의 [접근 시간](pi/chase.csv)은 PMU 적중률을 나타내지 않는다.
- [자동 튜닝](tuning/README.md)은 200개 프로세스의 측정에서 계획 유지 시 8,406회, 다시 준비할 때 8,776회로 손익분기점을 추정했다. 특정 KVM의 128³ FP32 조건이며 [C++](../../docs/tuning-costs.ko.md)과 [Python](../../docs/benchmark-python-total.ko.md)의 고정 기본값으로 사용하지 않는다.

## 대조 라이브러리와 검증

- [FFTW 3.3.10 비교](fft/README.ko.md)에서 1,024점 FP32 RFFT 최초 준비는 AXON 21.60µs, FFTW_ESTIMATE 2,138.82µs였다. 반복 호출은 2.663µs와 2.200µs로 FFTW가 빨랐다. FFTW는 비교 실행 파일에서만 사용했다.
- [V100과 직접 cuBLAS](cuda-reference.json)는 FP32 256³ 행렬곱을 같은 스트림과 버퍼에서 조건별 100쌍씩 비교했다. 호스트가 완료를 확인한 p50은 장치 상주 시 AXON 53.06µs와 직접 호출 48.53µs, 고정 호스트 왕복 시 165.81µs와 164.63µs였다. 직접 호출에서 별도로 측정한 CUDA 이벤트 시간은 두 경로의 비교에 쓰지 않았다.
- [Pi 시험](pi/checks.log)은 네이티브 8개와 Python 31개가 통과했고 SIMD 전용 시험 1개를 건너뛰었다. [CPU 최소 빌드](lean-final.log) CTest 70개, [CUDA·Python 빌드](published-data-check.log) 91개, [Linux x86-64 wheel 설치 후](wheel-tests.log) 51개가 통과했다. GitHub Actions 원격 실행은 확인하지 않았다.

## 원자료 확인

AXON 소스 루트에서 Python과 NumPy로 검증한다. 장치 접속, CUDA 설치, 카운터 권한은 필요 없다.

```bash
python3 -B benchmarks/performance-20261227/verify.py
python3 -B tools/device_profile.py index benchmarks/devices --check
python3 -B tools/profile_catalog.py --kind device --target raspberry-pi-zero-w
```

비교표와 시계열을 재검증하는 절차다. 실제 하드웨어를 다시 측정하려면 [프로파일 수집](../../docs/device-profiles.ko.md), [배치 회귀](../../docs/execution.ko.md), [프레임 측정](../../docs/python.ko.md#행렬곱에서-실수-fft로-연결하기), [CUDA 대조](../../docs/python-device.ko.md)를 참고한다. 아래는 Linux에서 기존 빌드와 후보 빌드의 GEMV를 비교하는 예다.

```bash
g++ -std=c++23 -O3 -Iinclude benchmarks/performance-20261227/gemv_compare.cpp -ldl -o compare
taskset -c "$CPU" ./compare "$OLD/libaxon_math.so" "$NEW/libaxon_math.so" > gemv.csv
```

기준 트리는 `6e336ca`에 선행 미커밋 변경이 포함된 상태다. Pi의 [기준](pi/sources-before.sha256)·[후보](pi/sources-candidate.sha256)·[최종](pi/sources-final.sha256) 소스와 [비교 바이너리](pi/binaries.sha256)·[최종 바이너리](pi/final-binaries.sha256)를 구분했다. 최종 프로파일과 비교 후보의 런타임 식별자는 다르고 수학 라이브러리의 SHA-256은 같다. 원자료 확인에는 각 실행의 식별자를 사용한다.
