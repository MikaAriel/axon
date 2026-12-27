# 128³ CPU 행렬곱에서 NumPy와 AXON의 시간 차이

2026-12-27 · [전체 시간표](groups.csv) · [반복문 비교](loops.csv) · [이전 6개 환경 시험](../auto-fleet-20261227/)

**Xeon w3의 기본 경로는 AVX2에 머물렀다.** Python 호출을 반복문에서 제거해도 같은 경향이 나타났다. 내장 AVX-512 커널의 선택을 미리 기록하고 별도 프로세스에서 복원하자 첫 1,000회 총시간이 NumPy보다 FP32 17.0%, FP64 22.5% 짧았다. 이 비교에는 별도 프로세스에서 처음 한 번 수행한 보정 비용이 빠져 있다.

## 비교 조건

- Xeon w3-2423 베어메탈의 논리 CPU 3, Xeon E5-2696 v4 KVM 게스트의 vCPU 11을 각각 사용했다. 두 장비에서 NumPy 2.5.1과 단일 스레드 BLAS를 썼다. Python은 각각 3.14.4와 3.12 계열이다. 프로세스의 CPU 허용 범위를 하나로 제한했다. 주파수와 호스트 부하는 고정하지 않았다.
- 각 정밀도·실행 경로별로 새 프로세스를 10번 띄웠다. 각 라운드의 실행 순서를 섞고 다음 라운드에서 뒤집었다. w3 160개와 E5 140개, 총 300개 측정 프로세스다. 같은 장비에서 반복한 결과이며 각 장비의 부팅은 한 번이다.
- 각 프로세스에서 1,000회씩 두 묶음을 실행했다. 두 번째는 A와 B의 값을 바꾸고 같은 Runtime에 계획을 다시 준비했다. 64바이트 정렬, C 연속 배열, 배치 1, 미리 할당한 출력, 시드 1729, −3~3의 정수값을 FP32·FP64로 사용했다. 매 묶음 뒤 FP64 기준 계산과 전체 출력이 같은지 확인했다.
- 표의 중앙값은 준비·실행·해제를 포함한다. 인터프리터 시작과 모듈 가져오기, 입력 생성, 출력 검증, 진단 조회는 제외했다. CPU 입력은 바뀔 수 있으며 고정 B 패킹을 쓰지 않았다. CPU 카운터는 새로 수집하지 않았다.

## 실제 시간

Xeon w3의 1,000회 중앙값이다. 단위는 ms다. 마지막 열은 각 라운드에서 첫 묶음 시간이 NumPy보다 짧았던 횟수다.

| 실행 방식 | FP32 첫 묶음 | FP32 두 번째 | FP64 첫 묶음 | FP64 두 번째 | 첫 묶음 승수 FP32 / FP64 |
|---|---:|---:|---:|---:|---:|
| NumPy 기본 | 26.98 | 24.87 | 55.63 | 53.31 | 기준 |
| AXON 기본 Auto | 43.64 | 42.09 | 86.32 | 85.69 | 0 / 0 |
| AXON 내장 선택만 복원 | **22.40** | 22.01 | **43.10** | 41.73 | **10 / 10** |
| AXON 공급자와 커널 선택 복원 | 119.12 | 18.38 | 140.97 | 40.65 | 0 / 0 |
| AXON 실행 시 보정 | 73.43 | 19.24 | 122.20 | 38.24 | 0 / 0 |
| AXON oneMKL 지정 | 31.52 | 17.89 | 51.14 | 37.91 | 0 / 8 |
| AXON OpenBLAS 지정 | 42.69 | 39.18 | 84.53 | 81.53 | 0 / 0 |
| NumPy Haswell 대조군 | 42.77 | 38.97 | 84.97 | 81.95 | 0 / 0 |

E5의 첫 묶음에서 내장 `panel_6` 선택을 복원하면 FP32는 NumPy 86.34ms에 AXON 84.49ms, FP64는 184.46ms에 181.19ms였다. 각각 9/10회 이겼지만 차이는 2.1%와 1.8%였다. 이 CPU의 기본 Auto는 92.74ms와 201.79ms였다. [원자료 w3](xeon.json) · [원자료 E5](e5.json)

## 원인 분리

1. **기본 선택.** [Python Runtime](../../python/_axon_policy.py#L492)은 일반 입력에서 일치하는 정책이나 보정 요청이 없으면 1,000회 조건에 자체 구현을 지정한다. [기본 커널 선택](../../src/matmul.cpp#L270)은 AVX2 FMA를 반환한다. AVX-512 지원을 켜서 빌드해도 [후보 측정](../../src/numeric.cpp#L440)을 거쳐야 4·6·8행 커널을 선택할 수 있다. w3 기본 Auto의 두 번째 준비 시간은 FP32 약 20µs, FP64 약 23µs에 불과했다.
2. **연산 자체.** 별도 시험에서 같은 수학 라이브러리의 커널을 C++에서 256회씩 반복해 20개 구간을 측정했다. w3 FP32의 회당 중앙값은 Python의 기본 AXON 계획 49.85µs, C++에서 직접 호출한 AVX2 50.98µs, NumPy 30.51µs, 내장 AVX-512 8행 22.08µs였다. FP64는 각각 104.18, 103.84, 62.39, 45.78µs였다. 기본 커널의 열세는 C++ 반복에서도 유지됐다. 이 시험에는 준비 비용이 없고 실행 시점도 달라 앞 표와 직접 뺄셈할 수 없다. [w3](xeon-loops.json) · [E5](e5-loops.json)
3. **명령어와 타일.** [w3 바이너리의 역어셈블 결과](isa.json)에서 AVX2의 YMM과 AVX-512의 ZMM 모두 벡터 FMA를 확인했다. [기본 타일](../../src/matmul_simd.inc#L212)은 FP32 4×16, FP64 4×8이다. AVX-512 8행은 8×32와 8×16으로 한 번에 처리하는 출력이 4배다. 4행 AVX-512도 두 정밀도 모두 20회 중 19회 NumPy보다 빨랐다. [다른 빌드의 과거 카운터](../acceleration-20261227/pmu.csv)에는 명령어 수 감소가 기록돼 있다. 최신 빌드의 실제 캐시 미스율은 이 시험에서 확인하지 않았다.
4. **BLAS 구현.** [NumPy matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)은 가능한 경우 최적화된 BLAS를 사용한다. w3에서 NumPy의 OpenBLAS는 SkylakeX, [기존 AXON 어댑터](../auto-fleet-20261227/totals/xeon-f32.json)는 Haswell 대상이다. [OpenBLAS의 CPU 경로 지정](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/)으로 NumPy 프로세스 한정 Haswell을 선택하자 시간 차이가 크게 줄었다. 두 라이브러리의 버전과 빌드는 다르다.
5. **복원 시 공급자 검증.** [후보 생성](../../src/numeric.cpp#L535)과 [라이브러리 식별](../../src/numeric_module.cpp#L56)은 저장한 공급자 측정값을 사용하기 전에 후보 파일을 확인한다. w3에서 전체 캐시의 내장 커널과 공급자 기록은 모두 적중했다. 새 프로세스의 첫 준비 약 101ms 중 약 88ms가 oneMKL 후보 파일 지문 계산에 들어갔다. oneMKL 관련 바이너리 합계는 390,765,816바이트다. 이 비용은 프로세스마다 관측했으며 매 곱셈에 부과되지 않는다. 기본 Auto의 지연과 별개다.

## 두 캐시를 비교한 방법

`disk_all`은 모든 공급자가 설치된 상태로 측정한 캐시다. `disk_builtin`은 동일한 확장과 수학 라이브러리를 임시 경로에 복사하고 외부 공급자 모듈이 없는 상태로 내장 커널만 측정했다. 캐시 생성은 모두 `calibrate=True, tune_kernels=True`로 했다. w3에서 내장 전용 사전 준비는 FP32 34.27ms, FP64 61.08ms가 들었다. 한 번 쓰고 폐기하면 이 비용을 회수하지 못한다.

두 캐시를 읽을 때는 모두 외부 공급자까지 설치된 원래 빌드로 돌아와 `cache_only=True, tune_kernels=True`로 실행했다. 내장 전용 기록의 `kernel_cache`는 `hit`, 공급자 인덱스는 미적중이라 공급자 모듈을 열지 않았다. 일반 Python의 공급자별 JSON 정책과 네이티브 수치 보정 캐시는 별도다. 임시 복사는 원인 분리를 위한 시험 절차다. 사용자의 설치 파일, 런타임 기본값과 공유 정책을 변경하지 않았다.

**개선 우선순위**는 프로파일 생성 시 내장 커널 선택을 독립적으로 저장하고, 준비 시 하드웨어·빌드·배치·호출 조건이 일치하면 그 선택을 먼저 재사용하는 것이다. 외부 공급자를 쓸 때는 해당 라이브러리 검증을 유지한다. 이득이 작은 E5와 다른 형상은 개별 측정 후 채택한다. 첫 사용부터 NumPy를 이기는지 판정하려면 미보정, 사전 보정, 재사용을 계속 분리해야 한다.

## 재현

기록을 검산할 때는 Python 표준 라이브러리만 필요하다. `verify.py`는 기록된 출력 검증 여부와 환경·빌드·표본 수·순서·시간 합산·선택 경로를 확인하고 CSV를 재구성해 대조한다.

```bash
cd benchmarks/gemm-dispatch-20261227
python3 -ISB verify.py
sha256sum -c SHA256SUMS
```

새 측정은 AXON 루트에서 수행한다. 아래 예시는 NumPy, threadpoolctl, Python 확장, AVX-512 후보, OpenBLAS와 oneMKL을 포함한 Linux x86-64 Release 빌드를 가정한다. CPU 번호와 빌드 경로를 장치에 맞춘다. `--haswell`은 AVX2 사용이 가능한 w3에서만 대조군을 추가할 때 사용했다. E5에서는 생략했다. 기존 측정 파일을 보존하도록 새 디렉터리에 출력한다.

```bash
B="$PWD/build"
T=benchmarks/gemm-dispatch-20261227
D=$(mktemp -d)
export PYTHONPATH="$B:$PWD/tools"
export LD_LIBRARY_PATH="$B:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B "$T/measure.py" --cpu 3 --haswell > "$D/xeon.json"
c++ -std=c++20 -O3 -shared -fPIC -Iinclude -Isrc "$T/repeat.cpp" -L"$B" -laxon_math -o "$D/probe.so"
python3 -B "$T/loops.py" --cpu 3 --probe "$D/probe.so" > "$D/xeon-loops.json"
python3 -B "$T/inspect_isa.py" "$B/libaxon_math.so" > "$D/isa.json"
```

기존 시험과 두 환경의 부팅, Python 확장, CPU 번호, NumPy와 AXON 런타임·수학 빌드 ID를 대조했다. w3의 재빌드한 oneMKL 어댑터는 임시 경로가 바이너리의 RUNPATH에 들어가 과거 어댑터와 해시가 다르다. 이전 oneMKL 정책을 강제 적용하지 않았다.
