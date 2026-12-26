# AXON Math 행렬곱과 FFT

[C++23 헤더](../include/axon/math/numeric.hpp) · [C 인터페이스](../include/axon/math.h) · [벤치마크](../tests/numeric_bench.cpp)

반복할 행렬곱과 FFT의 공급자를 자동으로 고르려면 [OpenBLAS·oneMKL 실행 계획](providers.ko.md)을 사용한다.

Linux에서 CMake 타깃 `axon::math`를 연결한다. 각 연산은 호출 스레드 하나에서 동기적으로 끝나며 호출자 소유의 버퍼를 사용한다. 별도 BLAS, FFT 라이브러리, oneTBB가 없어도 사용할 수 있다.

```cpp
#include <axon/math.hpp>
#include <array>
#include <complex>

int main() {
    using namespace axon::math;
    std::array<float, 6> a{1, 2, 3, 4, 5, 6};
    std::array<float, 6> b{1, 2, 3, 4, 5, 6};
    std::array<float, 4> c{};
    if (matmul<float>({a, 2, 3}, {b, 3, 2}, c) != AXON_OK) return 1;
    if (c != std::array<float, 4>{22, 28, 49, 64}) return 2;

    std::array<float, 1024> table{}, signal{}, recovered{};
    std::array<std::complex<float>, 513> bins{};
    signal[0] = 1;
    auto plan = FftPlan<float>::prepare(table);
    if (!plan) return 3;
    if (plan->rfft(signal, bins) != AXON_OK) return 4;
    if (plan->irfft(bins, recovered) != AXON_OK) return 5;
    return signal == recovered ? 0 : 6;
}
```

## 입력과 메모리

- `matmul<T>`는 행 우선 A[M,K]와 B[K,N]을 곱해 연속된 출력 M×N개에 쓴다. T는 `float` 또는 `double`이다. 행 간격은 원소 단위다. 예를 들어 `{data, 2, 3, 4}`는 3열 뒤에 1칸의 여유가 있는 2행이다. 입력끼리 공유할 수 있다. 출력이 어느 한 입력의 범위에 걸치면 쓰기 전에 거절한다.
- FFT 길이 N은 1 이상인 2의 거듭제곱이다. 정방향은 음의 지수, 역방향은 양의 지수와 1/N 배율을 사용한다. `fft`와 `ifft`는 복소수 N개를 제자리에서 변환한다. `rfft`는 실수 N개를 복소수 N/2+1개로 변환한다. `irfft`는 이 묶음을 받아 실수 N개로 복원하며 직류와 나이퀴스트 성분의 허수부를 무시한다. 실수 변환에는 입력과 겹치지 않는 출력이 필요하다.
- `FftPlan<T>::prepare(table)`은 전달한 실수 배열의 크기를 N으로 사용한다. 표가 차지하는 공간은 N × sizeof(T)다. 표를 변경하거나 반환하기 전에 이 계획을 사용하는 모든 호출을 마친다. 서로 다른 데이터로 동시에 호출할 때 같은 표를 공유할 수 있다. [메모리 풀에서 표를 빌리는 예제](../tests/numeric_test.cpp)를 참고한다.
- 단정밀도 1,024점의 표는 4,096 B다. 복소수 제자리 변환은 데이터 8,192 B가 더 필요하다. 실수 변환은 입력 4,096 B와 출력 4,104 B가 더 필요하다. 행렬곱에는 입력 패킹용 공간이 필요 없다. 이 수치는 버퍼 본문만 포함한다.
- C 함수에서 복소수 버퍼는 실수부와 허수부가 교대한다. 모든 길이와 간격은 실수 원소 수다. 예를 들어 1,024점 실수 변환의 출력 길이 인수는 1,026이다. 잘못된 크기·주소 범위·중첩·지원되지 않는 커널은 상태 코드로 반환한다.

## 가속 경로

`NumericKernel::automatic`은 CPU, 정밀도와 크기로 선택한다. 프로필 측정이나 파일 접근은 수행하지 않는다. `matmul_path<T>(m, n, k)`, `plan->path()`, `plan->real_path()`로 선택을 확인한다. 직접 비교할 때는 `NumericKernel::baseline`, `avx2`, `neon`을 지정할 수 있다. C에서 자동 선택은 `AXON_MATH_KERNEL_AUTO`다.

| 연산 | 구현 |
|---|---|
| [행렬곱](../src/matmul.cpp) | B의 최대 16 KiB를 여러 행에서 재사용하고 최대 8개 벡터 누산기를 사용한다. 넓은 행에서는 블록 깊이를 줄인다. x86은 AVX2와 FMA 지원을 각각 검사한다. 벡터 폭보다 좁으면 기본 구현을 쓴다. |
| [복소수 FFT](../src/fft.cpp) | 처음 두 단계를 합치고 각 단계의 회전 인자를 연속해서 읽는다. 16점 미만과 x86 자동 모드의 16점 단정밀도는 기본 구현을 쓴다. |
| 실수 FFT | 짝수·홀수 표본을 묶어 절반 길이의 복소수 FFT를 수행하고 중복 없는 주파수 성분을 계산한다. `real_path()`는 내부 복소수 변환의 경로다. |

ARMv7에서는 단정밀도에 NEON을 사용할 수 있고 배정밀도는 기본 구현으로 처리한다. AArch64는 두 정밀도 모두 NEON을 지원한다. FMA 사용 여부와 ARMv7의 매우 작은 부동소수점 수 처리 등에 따라 마지막 자리 차이가 생길 수 있다. 기본 구현에도 컴파일러의 자동 벡터화가 적용될 수 있다.

## 보드에서 확인

```bash
cmake -S . -B build-board -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF
cmake --build build-board --parallel 2 --target axon_profile axon_numeric_bench \
  axon_matmul_test axon_fft_test axon_numeric_test axon_runtime_allocations_test
ctest --test-dir build-board -R '^(matmul|fft|numeric|runtime_allocations)$' --output-on-failure
build-board/axon_profile --inspect
build-board/axon_numeric_bench > numeric.csv
```

기본 구현과 자동 선택을 같은 입력에서 순서를 바꿔 가며 40쌍씩 측정한다. `ns`는 호출 하나의 경과 시간이다. 준비와 정답 대조는 시간에서 제외한다. `bits`는 실수 하나의 비트 수다.
