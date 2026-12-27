# AXON 준비 비용과 반복 성능

2026-12-27 UTC · [장치 선택 API](../../docs/python-device.ko.md) · [커널](../../docs/numeric-kernels.ko.md) · [그래프 원자료](../execution/) · [풀 시험](../local-pool.ko.md)

이 자료는 합성 행렬의 단일 스레드 실행과 별도 다중 스레드 풀 시험을 기록한다. 각 표는 같은 실험의 행끼리 비교한다. 장치 간 전송이나 라이브러리 로드가 포함되는 범위는 표마다 다르다. 공유 실행 정책은 배포하지 않는다.

## CPU

Xeon w3-2423 베어메탈, 논리 CPU 3, Linux 7.0.0-48-generic, GCC 15.2, Release, PORTABLE, oneTBB 비활성. Python 3.14.4, NumPy 2.5.1의 OpenBLAS는 SkylakeX, AXON은 OpenBLAS 0.3.33 Haswell 단일 스레드와 oneMKL 2025.3을 사용했다. NumPy와 AXON의 OpenBLAS 빌드가 다르다.

| 128³ | AVX2 FMA | AVX-512 8행 | AVX2 명령어 | AVX-512 명령어 | oneMKL 명령어 |
|---|---:|---:|---:|---:|---:|
| FP32 | 41.20µs | 19.50µs | 621,028 | 259,242 | 239,021 |
| FP64 | 117.49µs | 50.16µs | 1,244,530 | 518,794 | 476,383 |

- [호출 시간](kernels.csv)은 준비한 함수를 40쌍씩 순서를 바꿔 호출한 중앙값이다. [원자료](wide.csv)는 FP32·64, 63·64·65·127·128·129열 등 14개 조건에서 4·6·8행 후보를 비교한 1,680쌍이다. 8행과 기존 구현은 벡터 폭과 행 묶음이 함께 달라진다.
- [명령어와 캐시](pmu.csv)는 별도 [카운터 시험](counters.json)에서 32개 계획 × 6반복 × 6이벤트를 측정했다. 준비된 Python 계획의 네이티브 반복문에서 호출 스레드의 사용자 영역만 셌다. 시간 보정된 계수를 반복 횟수로 나눈 값의 중앙값이다. 카운터 수집 구간은 풀 시험 등과 일부 겹쳤다. 시간 비교에는 이 구간을 제외하고 커널과 풀 시험을 각각 다시 수행했다. FP32 128³에서 L1D 읽기 미스는 AVX2 1,837회, AVX-512 2,972회, oneMKL 645회였다.
- [Python 총시간](totals.csv)은 두 번의 준비와 각 N회 실행을 경로별 새 프로세스에서 측정했다. 형상 4개 × 1·10·100·1,000회 × 9경로 × 6회로 864개다. FP32 128³ 1,000회는 NumPy 첫 그룹 26.49ms, 다음 그룹 24.91ms였다. 공급자 보정은 42.09ms와 17.88ms, 내장 커널까지 비교한 경우는 72.83ms와 20.20ms였다. 최초 준비 비용을 포함하면 두 자동 경로 모두 NumPy보다 느렸다. [FP32 127](total-32-127.json) · [128](total-32-128.json) · [FP64 127](total-64-127.json) · [128](total-64-128.json)

## 새 배열에 계획을 다시 연결하는 비용

[장치별 표](reuse.csv) · [프로세스별 기록](reuse.jsonl.gz)

FP32 128³, 가변 NumPy 입력, 호스트 출력, 7라운드. 프로세스마다 같은 정렬을 가진 서로 다른 두 입력 세트를 준비한다. 첫 그룹은 Runtime 생성부터 최종 출력까지, 두 번째 그룹은 새 배열 연결부터 최종 출력까지 걸린 시간이다. 매번 A의 원소 하나를 변경하고 마지막 전체 출력과 전송량을 확인한다. 해제·입력 생성·검증 시간은 별도다.

| 1,000회 재연결, 중앙값 | 기존 자동 | 새 자동 | 명시적 oneMKL | 새 자동 최초 그룹 |
|---|---:|---:|---:|---:|
| Xeon w3-2423 + RTX A4000 | 35.77ms | 18.79ms | 18.09ms | 707.42ms |
| Xeon E5-2696 v4 KVM + V100 | 117.27ms | 92.67ms | 82.77ms | 368.25ms |

각 장비의 GPU 0번과 CPU에 대해 1,000회 조건은 6개 프로세스를 사용했다. 1·10·100회와 GPU 1·2번은 조건당 1개다. Xeon의 GPU 0·2번은 RTX A4000, 1번은 RTX PRO 4000 Blackwell이며 드라이버는 620.73.04다. KVM은 논리 CPU 11, Tesla V100-SXM2-16GB와 드라이버 580.196.07이다. 기존 빌드는 GPU 0번에서만 비교했다. 각 장치는 별도 프로세스로 측정했다. 서로 다른 장치에 한 연산을 분할하지 않는다.

장치 비교에는 CUDA 초기화와 공급자 탐색이 포함된다. 1회 자동 선택은 Xeon 663.10ms, KVM 231.69ms였다. 호출 수가 적거나 사용할 장치가 정해진 경우 명시적 선택을 유지한다. 새 자동 재연결은 가장 빠른 명시적 경로의 중앙값보다 Xeon에서 3.9%, KVM에서 12.0% 길었다. 전체 장치에 5% 이내라는 목표를 적용할 근거는 부족하다.

## 풀과 주기 실행

[베어메탈 풀 표](xeon-pool.csv) · [원자료](xeon-pool-samples.csv.gz) · [RT VM 풀 표](rt-pool.csv) · [원자료](rt-pool-samples.csv.gz) · [주기 시험](rt.json)

할당자 한 명과 베어메탈 작업자 1·2·4·5명, VM 작업자 1·2·3명을 사용했다. 1·8 KiB, 작업자당 1·8·64개, 공유·전용·일괄 반환의 조합별로 1,000묶음을 실행했다. 총 126,000묶음에서 풀 고갈과 확장, 인계 복사가 없었다. 베어메탈 4명 × 64개 × 8 KiB에서 전용 대비 일괄 반환은 게시 횟수를 256회에서 8회로 줄였다. 전체 p50은 293.11µs에서 310.26µs로 늘었다. 공유 풀은 315.71µs였다.

Debian 6.12.122+deb13-rt-amd64 VM, 4 vCPU 중 2번 고정, GCC 14.2, 일반 스케줄링, 메모리 잠금 해제, FP32 GEMM 64³, AVX2, 주기 1ms, 매회 10만 번이다. 각 회차는 같은 실행 파일을 새로 시작했다.

| 기상 여유 | 건너뜀 | 완료 지연 | 예정부터 완료 p99 | 프로세스 CPU 시간 |
|---:|---:|---:|---:|---:|
| 0µs | 3 | 0 | 133.10µs | 5.15s |
| 100µs | 0 | 0 | 47.71µs | 6.53s |
| 100µs | 0 | 0 | 25.82µs | 6.99s |
| 0µs | 0 | 0 | 124.18µs | 4.52s |

실행 중 계측한 C++ 동적 할당과 페이지 폴트는 모두 0건이었다. 제출 전 만료와 실행 전 만료도 없었다. 100µs 여유는 CPU 소비를 늘렸다. 물리 코어 대응과 호스트 부하는 확인하지 못했다. 두 번의 관찰만으로 기한 준수를 보장하거나 공유 RT 프로파일을 만들지 않는다.

## 재현과 검증

[소스 지문](sources.json)은 변경된 파일의 SHA-256을 순서대로 기록한다. 다음 단계에서 값이 없으면 직전 값을 이어 쓰고 `null`은 제거를 뜻한다. 파일명은 저장소 기준 상대 경로다.

| 소스 | 용도 |
|---|---|
| `base` | 작업 시작 당시의 수정 사항을 포함한 기존 자동 경로 |
| `trial` | CPU 카운터 측정. 수집 도구는 이후 목록에 포함된 동일한 `benchmark_provider_counters.py`를 별도로 전송했다. |
| `candidate` | 커널, Python 공급자 비교, 풀, RT 및 첫 그래프 측정 |
| `final` | 짧은 호출과 보정 예산 경계 수정 후 장치 비교 및 두 번째 그래프 측정 |

복원한 모든 수치 표와 원자료 해시를 확인하려면 AXON 루트에서 아래 명령을 실행한다. GPU와 카운터 권한은 필요 없다.

```bash
(cd benchmarks/acceleration-20261227 && sha256sum -c SHA256SUMS)
python3 -B benchmarks/acceleration-20261227/summarize.py --check
```

시험 빌드에는 `AXON_WITH_PYTHON`, `AXON_WITH_CUDA`, `AXON_WITH_CUDA_OPS`, `AXON_WITH_OPENBLAS`, `AXON_WITH_ONEMKL`을 켰다. RT는 CUDA·외부 BLAS·Python을 끈 별도 빌드다. 아래는 해당 장비에서의 실행 예시다. `--collect`는 명시한 물리 CPU 시험 호스트에서 카운터 접근이 허용된 경우에만 사용한다.

```bash
export PYTHONPATH="$PWD/build"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 build/axon_numeric_bench --wide
python3 tools/benchmark_provider_counters.py --cpu 3 --collect
python3 tools/benchmark_python_total.py --rows 128 --k 128 --cols 128 --precision 32 \
    --rounds 6 --counts 1 10 100 1000 --cpu 3 --providers openblas onemkl --calibrate --tune-kernels --json
python3 tools/benchmark_device_reuse.py --cpu 3 --path auto --ordinal 0 --calls 1000
build/axon_pool_scaling_bench --iterations 1000 --samples samples.csv > pool.csv
python3 tools/check_pool_scaling.py pool.csv samples.csv
build/axon_periodic_bench --cpu 2 --gemm 64 --precision 32 --period-us 1000 \
    --iterations 100000 --require-rt --guard-us 100
```
