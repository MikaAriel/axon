# Python 행렬곱 총시간 측정 기록

[측정 도구](../../tools/benchmark_python_total.py) · [측정 범위와 결과 해석](../../docs/benchmark-python-total.ko.md)

## 2026-12-27 · Xeon E5-2696 v4 · KVM

아래 수치는 6라운드의 **묶음당 총시간 중앙값**이다. 단위는 ms다. 각 칸은 첫 묶음과 같은 프로세스에서 다시 준비한 두 번째 묶음 순서다. AXON 기본값은 `Runtime()`에 묶음당 호출 횟수를 지정한 `auto` 경로다. 직접 호출은 `axon.matmul(..., out=out)`을 사용한다.

| 입력과 원자료 | 호출 수 | NumPy 첫 회 / 재사용 | AXON 기본 첫 회 / 재사용 | AXON 직접 첫 회 / 재사용 |
|---|---:|---:|---:|---:|
| [FP32 (256×3) × (3×1)](xeon-e5-2696-v4-kvm/20261227/short32.json) | 1 | 0.1168 / 0.0095 | 0.2418 / 0.0267 | 0.0922 / 0.0033 |
| 같은 입력 | 64 | 0.2521 / 0.1512 | 0.5633 / 0.0586 | 0.0925 / 0.0437 |
| 같은 입력 | 4,000 | 8.6484 / 8.3817 | 2.0687 / 1.5439 | 2.8617 / 2.7332 |
| [FP64 (256×3) × (3×1), 4개 묶음](xeon-e5-2696-v4-kvm/20261227/short64.json) | 64 | 0.4391 / 0.2580 | 0.4851 / 0.1184 | 0.1348 / 0.1077 |
| 같은 입력 | 4,096 | 16.1519 / 15.9918 | 6.1863 / 5.7349 | 7.0833 / 7.0770 |
| [FP32 (128×128) × (128×128)](xeon-e5-2696-v4-kvm/20261227/square.json) | 30 | 2.9448 / 2.5870 | 3.3482 / 2.7854 | 2.8451 / 2.7571 |
| 같은 입력 | 256 | 24.5910 / 22.9516 | 23.9773 / 23.6825 | 23.4925 / 23.4056 |
| [FP32 (128×128) × (128×127)](xeon-e5-2696-v4-kvm/20261227/tail.json) | 30 | 3.2304 / 2.8632 | 4.0403 / 3.5764 | 3.4896 / 3.4843 |

- FP64 배치는 공통 오른쪽 입력을 사용한다. 표의 NumPy는 왼쪽과 출력을 2차원 뷰로 펼친 `numpy_flat`이다. 4,096회 호출에 행렬곱 16,384건을 수행했다. 일반 `numpy` 경로도 원자료에 포함했다.
- 짧은 작업에서는 준비 비용이 경로 선택에 영향을 준다. FP32 64회에서 기본 경로의 첫 준비는 0.5145ms였다. 같은 입력 4,000회에서 공급자 비교를 켜면 첫 묶음이 32.35ms까지 늘었다.
- 127열에서는 B를 고정한 `pack_snapshot`도 3.5051 / 3.2590ms로 NumPy보다 느렸다. 이 방법은 원본 B의 변경을 반영하려면 추가 메모리에 B를 다시 준비해야 한다.
- 처음에는 런타임 생성, 두 묶음 모두 계획 준비와 실행, 계획 해제를 포함한다. 가져오기, 입출력 배열 할당과 검증은 제외한다. 마지막 런타임 해제는 두 묶음을 합친 `lifecycle_ns`에만 포함한다.

## 조건과 재현 방법

Linux 6.8.0-155-generic, CPython 3.12.3, NumPy 2.5.1, NumPy OpenBLAS 0.3.33.112.0의 스레드 수는 1이었다. AXON은 GCC 13.3 Release, `PORTABLE`, `-fno-fast-math -ffp-contract=off`로 빌드하고 OpenBLAS와 oneMKL 모듈을 활성화했다. 장치 선택은 CPU로 고정했다.

[확장 모듈 빌드](../../docs/python.ko.md#빌드와-설치) 후 [외부 수치 모듈](../../docs/numeric-kernels.ko.md)을 같은 빌드에 준비한다. 각 경로와 호출 수마다 새 프로세스를 사용하고 인접한 두 라운드의 경로 순서를 반대로 정했다. 아래 네 시험을 서로 다른 논리 CPU에 고정해 동시에 실행했다. CPU 번호는 해당 시스템의 허용 집합에 맞게 바꾼다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
measure() {
    python3 -B tools/benchmark_python_total.py --rounds 6 --json "$@"
}
measure --cpu 5 --rows 128 --k 128 --cols 128 --counts 30 256 --providers openblas onemkl --packing --calibrate > square.json &
measure --cpu 7 --rows 128 --k 128 --cols 127 --counts 30 --providers openblas onemkl --packing > tail.json &
measure --cpu 9 --precision 64 --rows 256 --k 3 --cols 1 --counts 64 4096 --batch 4 > short64.json &
measure --cpu 11 --rows 256 --k 3 --cols 1 --counts 1 64 4000 --calibrate > short32.json &
wait
for result in square.json tail.json short64.json short32.json
do
    python3 -B tools/benchmark_python_total.py --check "$result" || exit 1
done
```

원자료에는 경로와 호출 수를 조합한 시험 354건과 각 시험의 두 묶음이 있다. 한 번 부팅한 VM에서 측정했고, 호스트 물리 코어의 독점 사용과 하드웨어 카운터는 확인하지 않았다. 이 기록은 진단용으로 보관하며 공유 프로파일을 만들지 않았다.

## 별도 주기 실행 점검

[주기 실행 원자료](../periodic-kvm-20261227.json)는 같은 VM에서 마지막 GPU 자동 계획 재사용 수정 전에 수집했다. `axon_periodic_bench --cpu 22 --gemm 64 --iterations 100000 --period-us 1000 --precision 32`를 기본값과 `--guard-us 150`으로 한 번씩 실행했다. 두 번 모두 측정 구간의 C++ 할당은 0건이었다.

| 대기 여유 | 예정 시점 건너뜀 | 제출 전 만료 | 늦게 완료 | 전체 기한 미준수 |
|---|---:|---:|---:|---:|
| 0µs | 4,949 | 10 | 90 | 5,049 / 100,000 |
| 150µs | 13,120 | 31 | 244 | 13,395 / 100,000 |

두 실행의 배경 부하와 실행 파일이 달랐다. 대기 여유의 효과를 이 수치만으로 판단할 수 없다. 커널에 PREEMPT_RT가 적용되지 않았고 FIFO 스케줄링과 메모리 잠금도 사용하지 않았다. 완료 지연 통계는 실제로 완료된 호출에만 해당한다.
