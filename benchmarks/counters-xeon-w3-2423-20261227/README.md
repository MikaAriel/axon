# Xeon w3-2423 베어메탈 CPU 성능 카운터

2026-12-27 UTC · [행렬곱 원자료](matrix.json) · [프레임 원자료](frames.csv) · [전체 경로 요약](summary.txt) · [측정 도구 설명](../counters.ko.md)

이 장치에서는 짧은 벡터를 반복해서 곱할 때 AXON의 준비된 계획이 빨랐다. 128행 행렬곱에서는 NumPy의 OpenBLAS가 8라운드 모두 빨랐다. FP32 정방 행렬곱에서 AXON은 L1 데이터 캐시 읽기 미스율이 낮았지만, 한 번 계산하는 동안 명령어를 81% 더 실행했다.

## 조건과 측정 범위

- Xeon w3-2423, 물리 6코어, 논리 CPU 12개, Ubuntu 26.04, Linux 7.0.0-48-generic. 가상화 감지 결과는 `none`이었다. 논리 CPU 3에 고정했다. 같은 물리 코어의 CPU 9는 다른 작업에서도 사용할 수 있었다. 주파수 정책은 `powersave`였다. L1D 48 KiB, L2 2 MiB, L3 15 MiB다.
- GCC 15.2, Release, `PORTABLE`, `-O3 -fno-fast-math -ffp-contract=off`. AXON 내장 AVX2·FMA 경로를 비교하기 위해 외부 BLAS 모듈, TBB, CUDA는 끄고 빌드했다. CPython 3.14.4, NumPy 2.5.1, OpenBLAS 0.3.33.112.0 SkylakeX를 사용했다. NumPy가 실제로 로드한 BLAS의 스레드 수는 1이었다.
- [측정용 연결 코드](pmu.cpp)는 [AXON 카운터](../../src/counters.cpp)로 호출 스레드의 사용자 영역만 측정한다. 시험 프로세스에만 `CAP_PERFMON`을 부여했고 `perf_event_paranoid`는 전후 모두 4였다. [권한 확인용 시험](probe.csv)은 본 측정에서 제외했다.
- 5개 입력 조건에 걸쳐 32개 경로 조합을 8라운드 측정했다. 프레임은 2개 크기와 3개 할당 방법을 8라운드 측정했다. 총 304개 측정 구간의 이벤트 1,824건 모두 `counted`였다. 각 이벤트의 실행 시간과 활성 시간이 같아 다중화 환산이 필요 없었다.
- 64바이트 정렬 입력과 출력을 재사용했다. 동일한 작은 정수 입력을 사용했고, 각 구간을 마친 뒤 FP64 참조 출력과 정확히 비교했다. 매 두 라운드의 실행 순서를 뒤집었다. 정해진 순서에서 측정된 모든 라운드를 포함한다.
- 아래 표는 예열 후 한 구간의 합계를 호출 수로 나눈 뒤 구한 8라운드 중앙값이다. Python 경로는 반복문과 호출 비용을 포함한다. 계획 생성과 결과 검사는 구간 밖이다. IPC는 명령어 수를 사이클 수로 나눈 값이다. L1D 미스율은 각 구간의 `L1-dcache-load-misses / L1-dcache-loads`를 먼저 계산했다. 일반 `cache-references`는 일부 구간에서 표본이 매우 적어 적중률 판단에 쓰지 않았다.

## 반복 연산

`auto`는 `Runtime(profile="off")`로 준비해 재사용한 AXON 내장 계획이다. `numpy`는 출력 배열을 지정한 `np.matmul`이다. FP64 벡터 4개는 오른쪽 입력이 공통이므로 NumPy에도 2차원으로 펼친 뷰를 전달했다. 두 경로 모두 호출당 곱 4건을 처리했다.

| 입력 | 경로 | 시간 µs | 사이클 | 명령어 | IPC | L1D 읽기 미스 수 | L1D 미스율 |
|---|---|---:|---:|---:|---:|---:|---:|
| FP32 256×3×1 | AXON | 0.102 | 325 | 1,825 | 5.61 | 0.003 | 0.0006% |
| 동일 | NumPy | 0.689 | 2,526 | 9,098 | 3.60 | 1.461 | 0.0652% |
| FP64 256×3×1, 4개 | AXON | 0.408 | 1,376 | 7,715 | 5.61 | 4.2 | 0.145% |
| 동일 | NumPy 펼침 | 1.234 | 4,636 | 15,534 | 3.35 | 138.6 | 2.152% |
| FP32 128×128×128 | AXON | 41.11 | 155,012 | 621,764 | 4.01 | 1,717 | 0.839% |
| 동일 | NumPy | 26.57 | 93,461 | 343,919 | 3.68 | 1,625 | 1.320% |
| FP32 128×128×127 | AXON | 46.73 | 172,591 | 689,764 | 4.00 | 2,980 | 1.342% |
| 동일 | NumPy | 30.90 | 110,469 | 385,342 | 3.49 | 1,847 | 1.365% |
| FP64 128×128×128 | AXON | 85.78 | 325,057 | 1,245,257 | 3.83 | 35,940 | 8.734% |
| 동일 | NumPy | 54.77 | 193,131 | 604,153 | 3.13 | 18,696 | 9.295% |

FP64 정방 행렬의 B를 매번 패킹하면 L1D 읽기 미스가 35,940건에서 5,482건으로 줄었다. 시간은 85.78µs에서 87.35µs로 늘었다. B를 준비할 때 한 번만 패킹한 경우는 88.34µs였다. 이 조건에서는 캐시 미스 감소가 처리 시간 단축으로 이어지지 않았다.

### 이전 AXON과 같은 C API로 비교

[기준 커밋](baseline)의 수학 라이브러리와 [작업 트리 소스](source.sha256)로 만든 라이브러리를 같은 프로세스에서 호출했다. 각 라이브러리의 실제 바이너리 지문은 `matrix.json`에 있다. `prior_c`와 `current_c`는 C++에서 C API 반복문을 실행하므로 위 Python 경로와 측정 범위가 다르다.

| 입력 | 이전 µs | 현재 µs | 이전 시간 / 현재 시간 |
|---|---:|---:|---:|
| FP32 256×3×1 | 0.0683 | 0.0688 | 0.99 |
| FP64 256×3×1, 4개 | 1.747 | 0.380 | 4.60 |
| FP32 128×128×128 | 69.44 | 42.23 | 1.64 |
| FP32 128×128×127 | 110.84 | 47.03 | 2.36 |
| FP64 128×128×128 | 155.85 | 88.30 | 1.77 |

### NumPy OpenBLAS 경로별 시간

[별도 비교](openblas_ab.json)에서 동일 CPU의 새 프로세스마다 `OPENBLAS_CORETYPE`을 바꾸고 `threadpoolctl`로 선택된 경로를 확인했다. 각 경로를 8회씩 순서를 바꿔 실행했다. 이 비교는 시간만 측정했다.

| 입력 | SkylakeX µs | Haswell µs |
|---|---:|---:|
| FP32 128×128×128 | 29.00 | 42.69 |
| FP32 128×128×127 | 29.99 | 43.18 |
| FP64 128×128×128 | 52.30 | 80.96 |

[OpenBLAS 함수의 정적 명령어 검사](blas-fma.csv)에서 SkylakeX의 두 행렬곱 함수에 ZMM 레지스터를 쓰는 FMA 명령이 있었다. Haswell의 두 함수와 이번 AXON 수학 라이브러리에서는 관측되지 않았다. CSV는 `objdump -d --disassemble=<함수>` 출력에서 `vfmadd`와 해당 레지스터가 함께 있는 줄 수다. 동적 실행 횟수는 측정하지 않았다. 커널별 차이에는 타일 크기와 명령어 배치도 포함되므로 벡터 폭만의 효과는 분리되지 않았다.

## 프레임 할당과 반환

한 번에 8개를 보관하고 검사한 뒤 함께 반환했다. 각 방법을 65,536번씩 8라운드 실행했다. 아래 값은 프레임 하나당 중앙값이다. 동일 크기의 세 방법은 검사 합계가 일치했다.

| 바이트 | 방법 | 시간 ns | 사이클 | L1D 읽기 미스 수 |
|---:|---|---:|---:|---:|
| 1,024 | 힙 | 40.37 | 160 | 0.0005 |
| 1,024 | 공유 풀 | 38.98 | 154 | 0.0004 |
| 1,024 | 스레드 전용 풀 | 39.26 | 159 | 0.0004 |
| 8,192 | 힙 | 227.81 | 929 | 123.07 |
| 8,192 | 공유 풀 | 199.43 | 814 | 124.17 |
| 8,192 | 스레드 전용 풀 | 201.12 | 818 | 124.34 |

8 KiB에서 공유 풀의 처리 시간이 힙보다 약 12.5% 짧았다. L1D 읽기 미스 수는 비슷했다. 단일 스레드 시험이라 동시 할당이나 교차 스레드 반환 시 경합은 확인하지 않았다.

## 준비 비용을 포함한 별도 측정

[총시간 측정 도구](../../docs/benchmark-python-total.ko.md)로 288건을 실행했다. 각 경로를 새 프로세스에서 시작해 준비와 실행, 계획 해제를 포함한 첫 묶음의 총시간을 구했다. 6라운드 중앙값이다. 이 파일에는 CPU 카운터가 없다.

| 입력 | 호출 수 | AXON 기본 ms | NumPy ms |
|---|---:|---:|---:|
| [FP32 256×3×1](total/short32.json) | 64 | 0.110 | 0.071 |
| 동일 | 4,000 | 0.510 | 3.180 |
| [FP64 256×3×1, 4개](total/short64.json) | 4,096 | 1.895 | 5.964 |
| [FP32 128×128×128](total/square.json) | 30 | 1.615 | 0.992 |
| [FP32 128×128×127](total/tail.json) | 30 | 1.753 | 1.141 |

동일 부팅에서 수집한 진단 기록이며 공유 정책으로 등록하지 않았다. 입력을 매번 교체하거나 여러 코어를 사용하는 작업, 실시간 지연 보장은 이 결과의 범위 밖이다.

## 검증과 재현

AXON 저장소 루트에서 다음 명령으로 저장된 파일을 검증한다. 카운터를 열지 않는다.

```bash
evidence=benchmarks/counters-xeon-w3-2423-20261227
(
    cd "$evidence" || exit 1
    sha256sum --check runner.sha256 measured.sha256 extra.sha256
    python3 -B summary.py matrix.json frames.csv | cmp - summary.txt
)
for f in "$evidence"/total/*.json
do
    python3 -B tools/benchmark_python_total.py --check "$f" || exit 1
done
```

새 측정에는 Linux x86-64 베어메탈, PMU 접근 권한, GCC, CMake, Python 개발 헤더와 NumPy, threadpoolctl이 필요하다. 시험 대상의 논리 CPU 3을 사용할 수 있는지 먼저 확인한다. 측정 당시 작업 트리의 파일과 일치하는지 [원본 지문](source.sha256)으로 검사한다. 이후 소스에서는 새 측정용 사본에서만 파일 목록과 지문을 갱신하고, 기존 결과와 별도 보관한다.

```bash
set -e
root=$PWD
evidence=$root/benchmarks/counters-xeon-w3-2423-20261227
work=$(mktemp -d)
cp "$evidence"/*.py "$evidence"/*.sh "$evidence"/pmu.cpp "$evidence"/baseline "$evidence"/source.sha256 "$work/"
mkdir "$work/prior"
git archive "$(cat "$work/baseline")" -- src include | tar -xf - -C "$work/prior"
cd "$work"
ln -s "$root" source
bash build.sh
build/axon_matmul_test
python3 -B run_pmu.py --cpu 3 --output matrix.json
python3 -B frames.py 3 frames.csv
python3 -B summary.py matrix.json frames.csv
python3 -B openblas_ab.py 3 > openblas_ab.json
bash total.sh
```
