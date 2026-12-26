# AXON 수치 연산 계획

[공개 C++ 헤더](../include/axon/numeric.hpp) · [C ABI](../include/axon/numeric.h) · [기존 단건 연산](numeric.ko.md) · [YAML 예제](../runtime.example.yaml)

반복할 크기는 초기화 때 준비하고 `execute`를 재사용한다. 기존 `axon::math`와 C 수학 함수는 계속 자체 커널로 동작한다. 준비한 계획은 다른 크기나 행 간격에 그대로 적용할 수 없다.

| CPU와 연산 | 후보 |
|---|---|
| Linux x86-64 FP32·FP64 행렬곱 | AXON, 전용 OpenBLAS, Intel oneMKL CBLAS |
| Linux ARMv7·AArch64 FP32·FP64 행렬곱 | AXON, 대상 보드용 전용 OpenBLAS |
| x86-64 실수·복소수 FFT와 역변환 | AXON, Intel oneMKL DFTI |
| ARM FFT, 필수 메모리 풀, `axon_only=1` | AXON |

## 빌드

`AXON_WITH_OPENBLAS`와 `AXON_WITH_ONEMKL`의 기본값은 `AUTO`다. `ON`은 필요한 파일이나 연결 검사가 실패하면 빌드를 중단하고 `OFF`는 해당 모듈을 제외한다. Linux 네이티브 구성은 모듈 질의도 실행한다. 교차 빌드는 연결을 검사한 뒤 대상 시스템의 계획 생성 시 호환성을 확인한다. 명시한 SDK는 대상 ABI용이어야 한다.

OpenBLAS 0.3.33 소스 디렉터리에서 실행하는 단일 CPU 타깃 빌드 예시다. `TARGET`은 실행 CPU에 맞춰 고른다. 여기서 사용한 x86-64 `HASWELL` 빌드는 AVX2·FMA 호환 CPU용이다. ARMv7과 AArch64의 시험용 타깃은 각각 `ARMV7`, `CORTEXA53`이었다. 다른 CPU까지 배포하려면 호환 타깃이나 OpenBLAS의 동적 아키텍처 빌드를 별도로 검증한다.

```bash
export OB="$HOME/sdk/axon-ob"
args=(TARGET=HASWELL SYMBOLPREFIX=axon_ob_ USE_THREAD=0 USE_LOCKING=1
      NO_LAPACK=1 NO_LAPACKE=1 NO_SHARED=1 NOFORTRAN=1 CFLAGS=-fPIC PREFIX="$OB")
make -j4 "${args[@]}" libs
make -j4 "${args[@]}" install
```

AXON 루트로 이동한다. `MKLROOT`는 호환되는 oneMKL CPU SDK의 루트다. 시험에는 2025.3.0을 썼다. 기본 모듈은 LP64·순차 실행·코어 계층에 연결하고 CPU별 커널과 VML 파일도 확인한다. 기본값과 자동 선택에서는 공급자 호출당 스레드 한 개를 사용한다.

```bash
cmake -S . -B build-numeric -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF \
    -DAXON_WITH_OPENBLAS=ON -DAXON_OPENBLAS_ROOT="$OB" \
    -DAXON_WITH_ONEMKL=ON -DAXON_ONEMKL_ROOT="${MKLROOT:?set MKLROOT}"
cmake --build build-numeric --parallel 4
ctest --test-dir build-numeric --output-on-failure
cmake --build build-numeric --target axon_numeric_provider_bench
build-numeric/axon_numeric_provider_bench matmul 32 256 auto
build-numeric/axon_numeric_provider_bench fft 64 4096 onemkl 4
```

보드용 빌드에는 `-DAXON_WITH_ONEMKL=OFF`를 지정한다. 자체 구현만 필요하면 `-DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_TBB=OFF`도 지정한다. OpenBLAS는 전용 접두어와 잠금이 있는 PIC 정적 아카이브를 요구한다. 시스템의 일반 BLAS와 NumPy의 전용 ILP64 라이브러리를 자동으로 연결하지 않는다. 빌더는 타깃의 `objcopy`로 전용 아카이브 복사본의 C 함수 이름을 정리하고 모듈에서 공급자 질의 함수만 공개한다.

## 서버에서 oneMKL 내부 병렬 처리 사용

큰 행렬곱 한 건을 병렬로 실행하려면 Linux x86-64에서 다음처럼 빌드한다. 기본값이 `OFF`인 `AXON_ONEMKL_THREADED`를 켜면 oneMKL GNU 스레드 계층과 `libgomp.so.1`이 필요하다.

```bash
cmake -S . -B build-threaded -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF \
    -DAXON_WITH_ONEMKL=ON -DAXON_ONEMKL_ROOT="$MKLROOT" -DAXON_ONEMKL_THREADED=ON
cmake --build build-threaded --target axon_profile --parallel 4
build-threaded/axon_profile --backend serial --max-threads 4 --vendor-threads 4 \
    --numeric matmul,f32,onemkl,1024,1024,1024
```

`--backend serial`은 배치의 외부 병렬 처리를 끈다. `--vendor-threads`와 YAML의 `runtime.numeric.vendor_threads`는 공급자로 `onemkl`을 직접 고른 행렬곱에만 적용된다. C와 C++에서는 `provider=AXON_NUMERIC_ONEMKL`, `vendor_threads=4`로 계획을 준비한다. FFT는 스레드 한 개를 유지한다. 여러 독립 작업을 `Runtime::run_numeric_batch`로 실행하면 내부 병렬 행렬곱은 한 번에 한 건씩 처리하고 단일 스레드 계획은 설정에 따라 oneTBB로 병렬 처리할 수 있다.

스레드 수는 호출당 상한이다. oneMKL은 작업량에 따라 더 적은 스레드를 쓸 수 있다. AXON은 호출 후 이전 스레드별 설정을 복구한다. 초기화한 CPU 예산과 준비 시 확인한 CPU 한도를 넘는 요청, CPU 목록이나 NUMA 노드를 지정한 런타임의 내부 병렬 요청은 거절한다. 실행 시 호출 스레드의 CPU 집합이 부족하거나 OpenMP 병렬 영역 안에서 중첩 실행을 요청하면 `AXON_NUMERIC_UNAVAILABLE`이 반환된다. 다른 작업이 CPU 예산을 점유 중이면 출력에 쓰기 전에 `execute`는 `AXON_NUMERIC_BUSY`를, `try_execute`는 빈 값을 반환한다.

## C++ 사용법

`axon::runtime`을 연결한다. 다음 예제는 한 런타임에서 두 연산을 준비한다. 선택 결과와 후보별 측정은 JSON으로 조회할 수 있다.

```cpp
#include <axon/runtime.hpp>
#include <array>
#include <iostream>

int main() {
    axon::Runtime runtime({.profile = axon::Profile::embedded});
    runtime.initialize();
    auto mm = axon::numeric_options(AXON_NUMERIC_MATMUL, 32, 64);
    mm.m = mm.k = 64;
    auto multiply = runtime.prepare_numeric(mm);
    std::array<float, 64 * 64> a{}, b{}, out{};
    if (multiply.execute(a.data(), a.size(), b.data(), b.size(), out.data(), out.size()))
        return 1;
    std::cout << multiply.diagnostics() << '\n';

    auto spec = axon::numeric_options(AXON_NUMERIC_RFFT, 32, 1024);
    spec.slots = 2;
    auto transform = runtime.prepare_numeric(spec);
    std::array<float, 1026> spectrum{};
    return transform.execute(out.data(), 1024, nullptr, 0, spectrum.data(), spectrum.size());
}
```

- `provider`는 `AXON_NUMERIC_AUTO`, `AXON_NUMERIC_AXON`, `AXON_NUMERIC_OPENBLAS`, `AXON_NUMERIC_ONEMKL` 중 하나다. 특정 AXON SIMD 커널을 지정하면 자동 선택도 AXON에 고정한다. 외부 공급자와 특정 AXON 커널을 동시에 강제할 수 없다.
- C에서는 `axon_numeric_options_v1`을 0으로 초기화하고 `struct_size`, `abi_version=1`, `vendor_threads=1`, 정밀도와 연산·크기를 채운다. `axon_numeric_create_v1`에 초기화된 런타임을 넘긴다. 계획은 독립적으로 유지된다. `axon_numeric_execute_v1` 호출을 모두 마친 뒤 `axon_numeric_destroy_v1`로 해제한다. 기존 런타임 옵션의 ABI는 그대로다.
- A[M,K], B[K,N]은 행 우선이고 `lda`와 `ldb`는 원소 단위다. 0이면 각각 K와 N이다. C[M,N]은 연속이며 입력과 겹치면 거부한다. 외부 공급자에는 32비트 부호 있는 정수 범위의 차원·행 간격·배열 범위만 전달한다.
- FFT 길이는 1 이상의 2의 거듭제곱이다. 복소수 데이터는 실수 스칼라 2N개, 실수 변환의 반스펙트럼은 2×(N/2+1)개다. 역변환은 1/N으로 정규화한다. `inplace=1`은 복소수 변환만 허용하며 입력과 출력 주소가 같아야 한다. oneMKL은 슬롯별로 descriptor를 미리 준비한다. 1~64개 슬롯을 넘는 호출은 빈 슬롯을 기다린다. 각 호출의 쓰기 버퍼는 서로 독립적이어야 한다.
- `pool_policy=required` 또는 `axon_only=1`은 외부 모듈을 열지 않는다. FFT에는 N개 실수 크기의 쓰기 가능한 `twiddles`와 `twiddle_count=N`을 지정한다. 계획 생성 시 표를 채우고 모든 복사본을 해제할 때까지 고정한다. 계획과 진단 메타데이터는 초기화 때 할당한다. 실행 중 자체 경로는 추가 작업 공간을 할당하지 않는다. 외부 라이브러리의 내부 할당과 매핑은 AXON 풀 밖에 있다.

## 선택과 실패 처리

```bash
mkdir -m 700 -p .numeric-cache
build-numeric/axon_profile --profile embedded --backend serial --cache-dir .numeric-cache \
    --numeric matmul,f32,auto,256,256,256 --numeric fft,f32,auto,4096
```

YAML은 Bulk 빌드에서 지원한다. `runtime.numeric.shapes`에 등록한 계획을 입력 순서대로 `runtime.initialize().numeric`에서 얻는다. CLI와 YAML은 최대 8개를 미리 등록한다. 개별 `prepare_numeric`은 별도로 호출할 수 있다.

자동 보정은 독립 참조값과 입력 보존을 검사한다. 커널 비교를 통과한 후보는 공개 호출 경로에서 다시 확인한다. 두 비교 모두 20쌍 중 12승 이상이어야 하고 다음 조건을 만족해야 한다.

| 프로필 | 중앙값 | p95 |
|---|---|---|
| `embedded`, `balanced` | 5% 이상 단축 | 증가 없음 |
| `throughput` | 5% 이상 단축 | 최대 10% 증가 |
| `latency` | 최대 2% 증가 | 5% 이상 단축 |

통과한 후보를 확인 측정 중앙값, p95, 모듈과 필요한 라이브러리 파일 크기 순서로 비교한다. 파일 크기는 실제 상주 메모리와 다르다. `expected_calls`를 지정하면 예상 총시간에 준비 비용을 포함한다.

`calibration_budget_bytes` 기본값은 4 MiB다. 예를 들어 패딩과 정렬 힌트가 없는 FP32 정방행렬 1024×1024의 보정에는 두 입력, 출력과 참조값을 합쳐 16 MiB가 필요하다. 여유가 있을 때만 한도를 올려 보정하고 동일한 캐시 디렉터리를 사용하면 이후 보정 예산을 0으로 낮춰도 저장한 측정값을 재사용할 수 있다.

```bash
args=(--backend serial --cache-dir .numeric-cache --numeric matmul,f32,auto,1024,1024,1024)
build-numeric/axon_profile "${args[@]}" --calibration-budget-bytes 16777216
build-numeric/axon_profile "${args[@]}" --calibration-budget-bytes 0
```

측정값을 재사용하기 전에 라이브러리 파일, 빌드, CPU·한도, 프로필, 행 간격과 정렬 힌트를 검증한다. 검증 비용은 후보별 `fingerprint_ns`에 표시된다. 캐시가 맞으면 `cache`가 `hit`이고 `calibration_peak_bytes`가 0이다. 모듈 매핑과 계획 메타데이터에는 여전히 메모리가 필요하다. 검증된 캐시도 없고 보정 예산도 부족하면 자동 선택은 자체 경로를 유지한다. 명시한 공급자는 보정 없이 준비한다. 실행 시 재측정하지 않는다.

모듈 누락·호환성 오류는 자동 모드에서 후보 제외 사유가 된다. 명시적으로 요청한 공급자가 없으면 준비 단계에서 오류가 난다. 입력 검사는 쓰기 전에 끝낸다. 계산 도중 오류가 나면 결과를 버리고 제자리 입력으로 다시 시도하지 않는다. 배포 시 `libaxon_math.so`와 같은 디렉터리에 승인된 모듈을 둔다. oneMKL은 내부 상태의 수명 때문에 프로세스 종료까지 매핑이 남을 수 있다.
