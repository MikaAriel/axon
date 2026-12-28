# AXON 수치 커널 선택과 검증

## 보드에서 확인할 값

같은 바이너리로 여러 기기를 지원하려면 기본값인 `AXON_CPU_TARGET=PORTABLE`을 유지한다. `NATIVE`는 빌드한 머신의 명령어를 다른 함수에도 허용한다. ARM 교차 빌드에서는 툴체인이 지정한 ABI와 FPU를 사용한다.

[직접 호출 API](../include/axon/math.h)는 호출 시 커널을 고른다. [준비형 API](../include/axon/numeric.h)는 계획 생성 시 모양과 커널을 확정하고, 매 호출마다 버퍼 길이와 정렬, 겹침을 검사한다. `AXON_NUMERIC_OPTIONS_INIT`으로 옵션을 초기화하고 `axon_numeric_create`로 계획을 만든다. 정렬 정보를 지정할 때는 `AXON_NUMERIC_LAYOUT_INIT`과 `axon_numeric_create_with_layout`을 사용한다. `axon_numeric_diagnostics`에서 `provider`, `kernel`, `fused`, `permutation`을 함께 확인한다. 자동 보정에 따라 기본 구현이나 외부 제공자가 선택될 수 있다. 외부 라이브러리 내부의 명령어는 확인하지 않으므로 `fused`는 `null`이다.

## 반복하는 배치의 병렬도 선택

같은 크기의 연산을 묶어 반복한다면 초기화할 때 `rt.prepare_numeric_batch(plan, jobs.size(), std::chrono::microseconds{5000})`로 배치 계획을 만들 수 있다. 마지막 인수는 호출 사이의 예상 유휴 시간이다. 예시의 5ms 대기는 보정할 때만 적용한다. 연속 호출이면 생략한다. 자동 모드에서는 사용 가능한 병렬도와 직렬 실행을 비교하고, 캐시를 켜면 작업 수와 유휴 시간도 캐시 키에 포함한다.

실행할 때는 같은 런타임에서 `rt.run_numeric_batch(batch, jobs)`를 호출한다. 작업 수는 준비할 때와 같아야 한다. 입력은 공유할 수 있고 각 출력은 모든 입력 및 다른 출력과 겹치지 않아야 한다. 제자리 변환은 지원하지 않는다.

## GEMV와 GEMM

행 우선 A[M,K]와 B[K,N]의 행 간격은 원소 수로 지정한다. `axon_math_matmul_path_f32`와 `axon_math_matmul_path_f64`에는 실제 `lda`, `ldb`를 넣는다. 패딩이 없는 입력은 `axon_math_matmul_packed_path_f32`와 `axon_math_matmul_packed_path_f64`로 조회할 수 있다.

| AXON 자체 경로 | FP32 K | FP64 K | 조건 |
|---|---:|---:|---|
| `gemv_short_avx2`, `gemv_short_avx2_fma` | 2, 3, 4, 8 | 2, 3, 4 | x86-64 AVX2, M≥8, lda=K |
| `gemv_short_neon` | 2, 3, 4 | 2, 3, 4 (AArch64) | ARMv7·AArch64 NEON, M≥8, lda=K |
| `gemv_short_scalar` | 2, 3, 4 | 2, 3, 4 | 해당 정밀도의 SIMD를 지원하지 않는 CPU, 자동 선택, M≥8, lda=K |
| `gemv_avx2`, `gemv_avx2_fma` | ≥16 | ≥8 | x86-64 AVX2, FMA 별도 감지 |
| `gemv_neon` | ≥8 | ≥4 | AArch64 NEON |
| `gemv_neon` | ≥8 | 지원 안 함 | ARMv7 NEON |

위 GEMV 경로는 모두 N=1, ldb=1인 경우에 사용한다. 짧은 FP32 내적은 여러 행을 묶어 B를 재사용한다. 예를 들어 256×3 행렬과 길이 3인 벡터를 곱하면 AVX2는 여덟 행씩, NEON은 네 행씩 A의 세 열을 레지스터 안에서 분리한다. 별도 전치 버퍼를 할당하지 않는다. AVX2는 FMA를 지원할 때만 `_fma` 경로를 사용한다. NEON은 AArch64에서 융합 곱셈·덧셈을 사용한다.

FP32의 `gemv_avx2_fma`는 K=32·64·256에서 고정 길이를 사용한다. K=32는 네 행을 한 번에 처리하고 각 행에서 기존 네 벡터의 합산 순서를 유지한다. NEON의 짧은 FP32 내적은 K=2·3·4에서 B를 행 반복문 밖에서 한 번 읽는다. 실행 경로 이름은 그대로 유지한다.

ARMv6에서는 `-DAXON_WITH_ARMV6_TILES=ON`으로 내장 AUTO의 정방형 GEMM 경로를 선택할 수 있다. 기본값은 OFF다. FP32·FP64 모두 A와 B의 행 간격이 논리 열 수와 같아야 한다. 16³과 32³은 `scalar_2x4`, 64³은 K와 N을 32개씩 나누는 `scalar_2x4_kn32`를 사용한다. 별도 패킹이나 작업 공간을 요구하지 않는다. 명시적 `baseline`, 패딩 입력, 다른 크기는 기존 경로를 사용한다. 이 옵션은 ARMv6 컴파일 대상에서만 사용할 수 있고 빌드 식별자에도 반영된다.

일반 GEMV는 K 방향으로 두 벡터 이상을 한 번에 누적하며 A의 행 패딩을 허용한다. 더 긴 입력은 두 행에서 B를 공유하고 행별로 독립 누산기 네 개를 사용한다. 표의 조건을 충족하지 않는 GEMV는 `baseline`에서 계산한다. 아래의 좁은 FP32 경로를 제외하고, 일반 GEMM은 N이 벡터 한 개보다 작거나 x86에서 M<4이면 `baseline`을 쓴다. 정렬이 벡터 폭에 못 미치는 입력도 스칼라 원소 정렬만 지키면 사용할 수 있다. AVX2에서는 남은 열의 유효 범위를 마스크로 제한하고 마지막 유효 열에서 벡터를 끝낸다. 벡터 한 개보다 작은 패널의 나머지는 스칼라로 계산한다. 다른 열과 달리 AVX2 나머지 열은 기존 순서대로 곱셈과 덧셈을 분리한다. x86의 K≥512인 GEMV에서 A의 행 간격이 벡터 폭의 배수이고 두 입력 시작점이 모두 벡터 경계에서 벗어나면, A의 각 행에서 첫 벡터 경계 앞의 몇 원소를 스칼라로 처리한다. 주소에 따라 덧셈 순서가 달라질 수 있다.

OpenBLAS와 oneMKL은 N=1이면 `cblas_sgemv` 또는 `cblas_dgemv`로 실행한다. 이때 `incX=ldb`, `incY=1`이므로 패딩된 B도 지원한다. 계획 생성 시 LP64 정수 범위와 모듈의 심벌 출처를 확인한다. 각 제공자의 내부 작업 공간에는 자체 커널의 무할당 보장이 적용되지 않는다.

### 좁은 FP32 행렬곱

[BLIS의 작은 행렬 성능 비교](https://github.com/flame/blis/blob/master/docs/PerformanceSmall.md)는 한두 차원만 작은 경우를 정방형과 구별하고 형상에 따라 작은 행렬 전용 방식과 일반 방식을 전환한다. AXON은 이 구분을 참고해 [자체 커널](../src/matmul.cpp)에서 출력 열이 적은 경우를 처리한다.

- x86-64에서 AVX2를 실행할 수 있고 FP32, M≥6, 2≤N≤7, 7≤K≤64이면 AUTO와 AVX2가 처음 선택하는 경로는 `narrow_avx2`다. 명시적 `baseline`, N=1의 GEMV, N≥8, FP64, NEON과 AVX-512 후보의 선택 규칙은 유지된다. 이 범위는 모든 CPU의 최적 경계로 검증된 것은 아니다.
- A 여섯 행을 동시에 누산하고 남은 행은 하나씩 처리한다. B 행의 양 끝에서 N=2~4는 두 원소씩, N=5~7은 네 원소씩 읽는다. 예를 들어 N=7은 열 0~3과 3~6으로 한 벡터를 만든다. 열 3은 양쪽에서 같은 값으로 계산하고 저장한다. 마지막 행까지 경계를 지키며 패딩과 벡터 폭보다 작은 정렬을 허용한다. 패킹 공간이나 실행 중 메모리 할당은 없다.
- K 순서를 유지하며 원래 스칼라 경로와 동일하게 곱셈과 덧셈을 분리한다. 진단에는 `fused=false`가 표시된다. `tune_kernels`를 켜고 기존 보정 조건을 충족하면 스칼라 기준과 비교한다. 실제 선택은 계획의 `provider`, `kernel`, `kernel_trials`에서 확인한다. 보정 결과와 외부 공급자 순위는 형상과 하드웨어에 따라 달라질 수 있다.
- [경계 시험](../tests/matmul_test.cpp)은 짧은 마지막 행, 패딩, 비정렬 시작점, 보호 페이지, 유한 극값, 무한대·NaN과 반올림을 확인한다. [보정 시험](../tests/numeric_calibration_test.cpp)은 진단과 캐시 재사용, 명시적 경로를 검사한다.

### GEMM 타일과 선택적 패킹

AVX2·FMA 내장 경로에서 M·N·K가 모두 256 이상이면 B의 64바이트 폭 두 구간을 최대 256행씩 묶어 6행 타일로 계산한다. 입력과 겹치지 않는 연속 출력의 마지막 32KiB와 정렬 여유 공간을 임시로 쓰고, 그 부분의 행은 마지막에 빠짐없이 계산한다. 추가 힙 할당과 스레드별 버퍼가 필요 없다. 이 작업은 한 호출 안에서 끝나며 B를 보존하는 스냅샷 패킹과 구분된다.

일반 자동 선택에서 세 차원이 각각 256 이상이고 연속 배치이며 예상 호출 수가 20 이상인 AVX2·FMA CPU는 기본 보정 예산 안에서 BLAS 모듈을 우선 시도할 수 있다. 고정 풀, 실시간, 수동 모드 및 별도 보정 한도에는 적용하지 않는다. 보정 작업 공간이 부족한 경우에도 기본 설정에서는 검증된 ABI와 스레드 조건을 만족하는 모듈로 직접 준비할 수 있다. 진단의 `shortfall_bytes`는 합성 보정 작업에 부족한 메모리다.

일반 SIMD 커널은 B의 벡터 두 개를 읽어 네 행의 누산기에 재사용한다. 출력 열 수와 K를 나눠 처리하므로 외부 패킹 공간이 필요 없다. `RuntimeOptions::tune_kernels`를 켠 자동 준비는 SIMD를 쓸 수 있는 M≥6, N≥16, K≥16 행렬에 대해 추가 후보를 비교한다.

- `panel_4`, `panel_6`는 각각 네 행과 여섯 행을 처리한다. L2 용량의 1/4과 K를 이용해 B의 열 폭을 줄이고 L1 데이터 캐시의 절반을 기준으로 K 블록 깊이를 정한다. 실제 크기는 `panel_width`와 `panel_depth`로 확인한다.
- `packed_b`는 출력 열 일부에 필요한 B를 매번 연속 버퍼에 복사한다. 준비할 때만 버퍼를 예약한다. 복사까지 포함해 기존 경로보다 빠른 경우에만 선택한다. 공유 계획을 동시에 실행해 작업 공간이 사용 중이면 같은 타일로 B를 직접 읽는다.
- 고정 풀을 요구하거나 `axon_only`가 설정됐거나 보정 예산이 부족하면 자동 패킹을 생략한다. `NumericPlan::requirements().execution_scratch_bytes`는 선택한 경로가 확보한 작업 공간 크기다. 호출자가 이 크기만큼 다시 할당할 필요는 없다.

C++에서 `prepare_numeric(options, alignment, expected_calls, &selection)`에 `NumericSelection`을 넘기면 준비 결과가 재사용 가능한지와 후보 모듈이 의존한 파일 경로를 얻는다. 재사용 시 파일과 하드웨어, 실행 환경을 다시 확인해야 한다. 이 목록에 사용자 배열 주소는 포함되지 않는다.

### AVX-512 행렬곱 후보

x86-64의 GCC·Clang 빌드는 기본적으로 AVX-512F 전용 함수를 포함한다. `AXON_CPU_TARGET=PORTABLE`을 유지하며 실행 중 AVX2, FMA, AVX-512F와 운영체제의 벡터 레지스터 지원을 확인한다. `-DAXON_WITH_AVX512=OFF`로 후보를 빌드에서 제외할 수 있다. 이 옵션은 보정 캐시를 구분하는 빌드 식별자에 포함된다.

일반 C 호출은 기존 ISA 선택을 유지한다. 연속 128³ 내장 계획에서 ISA를 지정하지 않고 예상 호출이 20회 이상이면 AVX-512 8행 또는 AVX2·FMA 6행 타일을 쓸 수 있다. 자동 계획에 `RuntimeOptions::tune_kernels = true`를 지정하면 N≥16, K≥16에서 M에 들어가는 타일만 비교한다. `avx512_4_fma`, `avx512_6_fma`, `avx512_8_fma`는 각각 4·6·8행을 누적한다. FP32는 벡터당 16열, FP64는 8열을 계산한다. 마지막 벡터에서 유효 열만 읽고 곱셈·덧셈과 저장에 같은 마스크를 쓴다. 실행 중 별도 패킹 공간이 필요 없다.

계획 진단의 `avx512_candidates`는 후보 등록 여부를 표시한다. `available`이면 후보가 있으며 `kernel_trials`에 각 비교 결과가 남는다. `unsupported`는 CPU 또는 운영체제 미지원, `not_built`는 전용 함수가 빠진 빌드, `ineligible`은 후보 조건에 맞지 않는 입력, `not_requested`는 비교 절차를 시작하지 않은 경우다. 최종 선택은 `provider`와 `kernel`로 확인한다.

```bash
cmake --build build --target axon_matmul_test axon_numeric_bench
build/axon_matmul_test
build/axon_numeric_bench --wide > wide.csv
```

`--wide`는 같은 입력에서 AVX2 FMA와 세 후보를 한 쌍씩 번갈아 4회 예열하고 40회 측정한다. 63·64·65열과 127·128·129열, M=37·N=67·K=113의 두 정밀도를 검사한다. 실행 불가 시 종료 코드 77을 반환한다. CSV의 `ns`는 준비 비용을 제외한 커널 1회 시간이다. 최초 준비와 재사용 비용은 [Python 총시간 시험](benchmark-python-total.ko.md)으로 따로 확인한다.

## FFT와 실수 FFT

아래 길이 L은 실제 복소 변환 길이다. 복소 FFT는 L=N, 실수 FFT는 L=max(1,N/2)이다. N은 양의 2의 거듭제곱이어야 한다.

| `permutation` | 선택 조건 |
|---|---|
| `none` | L=1 또는 2 |
| `rbit` | ARMv7 또는 AArch64에서 비트 반전 명령을 사용할 수 있는 빌드 |
| `bmi1_bmi2` | x86 AVX2 경로에서 L≥1024이고 CPU가 BMI1과 BMI2 모두 지원 |
| `ctz` | 나머지 경우 후행 0 개수로 역순 인덱스를 갱신 |

L≥4이면 앞 절반의 짝수 인덱스만 역순으로 계산한다. 나머지는 상하위 비트의 대칭성으로 구한다. x86의 1024점 기준은 작은 변환에서 별도 BMI 함수 호출을 피하는 정적 기준이다. 이 기준이 모든 CPU에서 가장 빠르다고 보장할 수 없다. BMI 경로는 `TZCNT`와 `SHRX`를 함께 사용한다. 일반 구현의 0이 아닌 입력에 대해서도 역어셈블러가 `TZCNT`를 표시할 수 있다. ARM의 RBIT는 NEON과 독립적으로 쓸 수 있다.

- L<16은 기본 연산을 사용한다. x86 FP32 16점은 자동 선택 시 기본 구현을 유지하며 AVX2를 명시할 수 있다. ARMv7 FP64는 기본 구현을 쓴다.
- SIMD 커널은 8점 계산 후 연속 두 단계를 radix-4로 합친다. 남은 한 단계에는 radix-2를 사용한다. 앞 단계는 512점 이하의 독립 구간마다 처리한다. 역변환은 마지막 저장과 정규화를 합친다.
- x86 AVX2에서 FMA를 별도 검사한다. AArch64는 FMLA와 FMLS를 사용하며 ARMv7 NEON에서는 융합을 가정하지 않는다. 전역 자동 결합을 꺼도 명시적인 융합 명령은 남는다. 누적 순서와 반올림이 달라질 수 있다.
- AXON FFT는 N개 실수 크기의 회전 인자 표를 재사용한다. 별도 출력은 순열과 입력 이동을 합치며 입력을 보존한다. 실수 역변환은 먼저 출력 버퍼에서 복소 입력을 복원한다. 별도 인덱스 표나 실행용 2N 버퍼는 요구하지 않는다.

## 스칼라 수치 커널 측정과 선택

일반 호출과 기본 실행 계획은 기존 AUTO 선택을 유지한다. ARMv6처럼 SIMD 경로를 쓸 수 없는 장치에서는 형상별로 스칼라 구현을 비교할 수 있다. 후보는 별도 작업 공간을 할당하거나 입력을 패킹하지 않는다.

| 연산 | 비교하는 구현 |
|---|---|
| GEMM | `scalar_hoist`는 A 원소를 열 반복 전에 읽는다. `scalar_2x2`, `scalar_2x4`는 두 행에서 B를 공유하고 출력을 누산한다. `_kn32`, `_kn64`는 K와 N을 각각 32 또는 64 단위로 나눠 부분합을 저장한다. |
| GEMV | `gemv_scalar_2x1`은 벡터 원소를 두 행에서 재사용한다. 패딩과 마지막 홀수 행도 처리한다. |
| FFT·RFFT | `fft_scalar_tile128`, `fft_scalar_tile256`, `fft_scalar_tile512`는 순열 뒤 초기 단계를 타일별로 계산한다. 실수 변환의 내부 FFT 길이는 max(1,N/2)다. |
| IFFT·IRFFT | 같은 타일 후보와 별도로 `ifft_scalar_scaled`가 마지막 나비 연산에서 정규화한다. |

### 장치에서 비교하기

저장소 루트에서 실행한다. 메모리가 작은 보드에서는 빌드 작업 수를 1로 제한할 수 있다.

```sh
cmake -S . -B build-scalar -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF -DBUILD_TESTING=ON
cmake --build build-scalar -j1 --target axon_numeric_bench axon_profile \
  axon_matmul_test axon_fft_test axon_numeric_calibration_test
ctest --test-dir build-scalar --output-on-failure -R '^(matmul|fft|numeric_calibration)$'
build-scalar/axon_numeric_bench --scalar > scalar.csv
```

`--scalar`는 SIMD 장치에서도 FP32·FP64 기준 구현과 후보를 직접 비교한다. `--scalar-large`는 128×128, 256×256 정방행렬을 추가하므로 저사양 보드에서는 시간이 오래 걸린다. 옵션 없이 실행하면 기존 baseline·AUTO 비교를 수행한다.

CSV에서 연산, 정밀도, 형상, `comparison`과 `pair`가 같은 `baseline`과 `trial` 행을 짝지어 비교한다. 예열 4쌍 뒤 실행 순서를 바꿔 가며 40쌍을 기록하고 각 결과를 기준 구현과 대조한다. `phase` 행은 복소 FFT 기준 구현의 순열·나비 연산·역변환 정규화를 따로 잰 진단값이다. 측정에는 함수 호출과 시계 읽기 비용이 포함된다. 이 CSV는 실행 계획을 변경하지 않는다.

### 보정하고 다시 사용하기

```sh
cache=$(mktemp -d)
set -- --profile embedded --backend serial --cache-dir "$cache" --tune-kernels \
  --pool-policy required --memory-budget 32768 --numeric matmul,f32,auto,32,32,32
build-scalar/axon_profile "$@" --retune --json > calibration.json
build-scalar/axon_profile "$@" --cache-only --json > replay.json
```

위 예제는 고정 풀 정책으로 외부 제공자 비교를 제한한다. C++에서는 `RuntimeOptions::tune_kernels = true`와 자동 최적화를 사용하고, 내장 커널만 비교할 때 `NumericOptions::axon_only = 1`을 지정한다. FFT에 이 설정을 사용하면 호출자가 계획의 수명 동안 유지할 N개 실수 크기의 `twiddles` 버퍼와 `twiddle_count`를 제공해야 한다.

- 제공자와 커널을 모두 자동으로 설정한다. `provider=axon`, 명시 커널 지정, 수동 최적화에서는 내장 비교를 생략한다. AUTO가 SIMD를 선택한 형상에서는 기존 SIMD와 baseline 비교를 유지한다.
- 보정은 독립 계산과 입력 변경 검사를 거친다. embedded에서는 연산과 호출 경로 각각 20쌍 중 12승 이상, 중앙값 5% 이상 단축, p95 악화 없음이 필요하다. `expected_calls`가 있으면 준비 비용도 반영한다. 보정 p95는 배치 기준이며 실제 요청의 기한 준수율은 별도로 측정한다.
- `numeric[]`의 `kernel`과 C++의 `NumericPlan::kernel_name()`이 실제 선택 결과다. `kernel_trials`에서 후보별 표본과 탈락 이유를 확인한다. `kernel_cache`는 내장 비교 캐시이며 런타임과 제공자 캐시가 각각 따로 있다.
- 캐시에는 현재 빌드, 하드웨어, 형상, 정렬과 후보 목록에 대응하는 표본을 저장한다. `--cache-only`에서 일치하는 표본이 없거나 새 보정이 시간·메모리 한도 때문에 중단되면 기존 구현을 유지한다. 시간 제한은 실행 중인 커널을 즉시 중단하지 않으므로 주기 작업 전에 보정을 마친다.

## 측정 범위

FFT의 선택적 2N 버퍼 효과도 별도로 확인했다. 다음은 Xeon E5-2696 v4 KVM 게스트의 논리 CPU 13에서 FP32 16,384점 정방향을 5회 × 60개 표본으로 비교한 임시 후보 실험이다. 입력을 64바이트에 맞추고 실행 순서를 섞었다. 수치는 개발 중 후보의 중앙값과 p95로, 배포 빌드의 성능 보장은 아니다.

| 후보 | 추가 실수 원소 | 중앙값 µs | p95 µs |
|---|---:|---:|---:|
| 제자리 구간별 radix-4 | 0 | 151.898 | 164.438 |
| Stockham 교대 버퍼 | 2N | 157.571 | 197.481 |
| 별도 버퍼에서 순열과 계산 후 복사 | 2N | 201.727 | 321.897 |

추가 메모리가 필요한 두 후보는 이 조건에서 모두 느려서 실행 경로에서 제외했다. ARMv7 Cortex-A7과 AArch64 Cortex-A53은 QEMU로 정확성과 명령어 호환성을 점검했다. 실제 보드의 발열, 메모리 대역폭, 지연 분포는 기기에서 별도로 측정해야 한다.

C++에서 탐색 전에 고정 비용, 건당 전송·재배치 비용과 예상 호출 수를 함께 비교하려면 [탐색 비용 판정](tuning-costs.ko.md)을 사용한다.
