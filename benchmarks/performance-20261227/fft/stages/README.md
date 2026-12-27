# 1,024점 FP32 실수 FFT의 단계별 시간

[측정 원본](times.csv)은 Xeon E5-2696 v4 KVM의 CPU 11에서 [앞선 비교](../README.ko.md)와 같은 AXON 수학 라이브러리로 수집했다. 입력 1,024개를 짝수·홀수 순서의 복소수 512개로도 해석할 수 있다. AVX2와 FMA를 사용하는 같은 함수를 세 경로에서 호출했다. 6회 예열 후 120라운드 동안 여섯 가지 실행 순서를 번갈아 사용했다. 각 구간에서 512회 호출한 시간의 평균을 ns 단위로 기록했다.

| 구간 | 호출당 중앙값 |
|---|---:|
| 내부 512점 복소 FFT | 1,386.67ns |
| 미리 준비한 실수 FFT | 2,610.64ns |
| 공개 실수 FFT API | 2,651.83ns |

각 라운드에서 준비한 실수 FFT와 내부 복소 FFT의 시간 차이를 계산하면 중앙값이 1,224.56ns다. 공개 API 시간에 대한 라운드별 비율의 중앙값은 46.14%였다. 공개 API와 준비한 실수 FFT의 차이는 40.09ns였다. 두 차이는 경로 간 차분 추정치이며 음수 관측도 포함했다. 실수 FFT 경로의 마지막 출력은 각 묶음 후 공개 API 기준값과 비교했다. 독립 DFT와의 오차는 [별도 시험](../summary.csv)에서 확인했다.

[FFTW 계획 출력](fftw.txt)에는 비교용 FFTW 3.3.10 빌드에서 선택된 SSE2 및 AVX 연산이 표시된다. 두 구현의 단계 구성이 달라 이 자료만으로 최적화 후의 속도를 예측할 수 없다.

## 재측정

AXON 루트에서 같은 소스로 빌드한 디렉터리를 `BUILD`에 지정한다. [재현 도구](delta.cpp)는 측정 순서와 계산식을 유지하고 진단을 표준 오류로 분리해 CSV만 출력한다. CPU 번호는 환경에 맞춰 지정한다.

```bash
d=benchmarks/performance-20261227/fft/stages
g++ -std=c++23 -O3 -ffp-contract=off -Iinclude -Isrc "$d/delta.cpp" \
  -L"$BUILD" -laxon_math -o "$BUILD/rfft-stages"
LD_LIBRARY_PATH="$BUILD" taskset -c "$CPU" "$BUILD/rfft-stages" > "$BUILD/stages.csv"
```
