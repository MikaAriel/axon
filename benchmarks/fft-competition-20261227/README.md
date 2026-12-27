# CPU 실수 FFT와 신호 프레임 비교

2026-12-27에 KVM 게스트의 Xeon E5-2696 v4 CPU 24 한 개에서 측정했다.
동일한 Release 소스에 `src/fft.cpp`와 `src/fft_avx.inc`만 교체했다.
기준 코드는 `ab8601f`의 두 파일이다. AVX2에서 RFFT와 IRFFT의
대칭 주파수 쌍을 FP32 네 쌍, FP64 두 쌍씩 처리한다. 추가 작업 버퍼는 없다.
GCC 13.3, Python 3.12.3, NumPy 2.5.1, FFTW 3.3.10을 사용했다.

## 재측정 결과

FP32 실행 시간 중앙값을 µs로 표시했다. 준비 비용은 [전체 표](summary.csv)에 따로 있다.

| 경로 | 길이 | 기존 | 개선 | 외부 기준 | 외부 기준 이름 |
| --- | ---: | ---: | ---: | ---: | --- |
| C RFFT | 256 | 0.657 | 0.436 | 0.554 | FFTW |
| C RFFT | 1024 | 2.656 | 1.767 | 2.212 | FFTW |
| C RFFT | 4096 | 12.006 | 8.145 | 9.652 | FFTW |
| Python RFFT | 64 | 0.330 | 0.291 | 8.817 | NumPy |
| Python RFFT | 1024 | 2.875 | 1.906 | 21.419 | NumPy |
| Python IRFFT | 1024 | 3.010 | 2.128 | 19.568 | NumPy |
| Python RFFT | 16384 | 66.436 | 52.351 | 290.992 | NumPy |
| Python 프레임 그래프 p50 | 1024 | 13.626 | 12.817 | 42.538 | NumPy |
| Python 프레임 그래프 p99 | 1024 | 28.254 | 26.902 | 67.062 | NumPy |

- C 비교는 길이마다 새 프로세스 4개에서 같은 입력으로 실행 순서를 번갈아 20쌍씩 측정했다. 준비한 FFTW 계획은 `FFTW_ESTIMATE | FFTW_PRESERVE_INPUT`을 사용했다. 한 구간에서 262144 / 길이만큼 호출하고 입력 보존과 FP64 직접 DFT 오차를 검사했다. AXON과 FFTW는 동일 프로세스에서 비교했고, 기존 빌드와 개선 빌드는 프로세스를 분리해 같은 실행 번호와 구간을 짝지었다.
- Python은 시드 4개로 프로세스를 새로 열고 빌드 순서를 교대했다. FP32·FP64의 정방향과 역방향을 각각 100회씩 10구간 측정했다. AXON은 준비한 계획을 재사용하고 두 구현 모두 출력 버퍼를 재사용했다. 프레임에는 3채널 합성 신호 복사, GEMV, RFFT, 크기와 최댓값 위치 계산이 포함된다. 모든 프레임의 주파수 피크·스펙트럼을 검증했고 버퍼 풀 증설은 0회였다.
- CSV의 실행 시간은 C의 구간당 평균 또는 Python의 프로세스별 통계의 중앙값이다. `paired_axon_over_other`는 각 짝의 실행 시간 비율의 중앙값이며 작을수록 AXON이 빠르다. 1024점 C RFFT는 FFTW보다 80쌍 모두 빨랐고 짝별 단축률 중앙값은 20.36%였다.
- [첫 측정](prior.csv)에서도 1024점 C RFFT가 FFTW보다 80쌍 모두 빨랐다. 첫 측정에서 FP64 프레임 그래프 p50은 기존 대비 0.20% 느렸고, 재측정에서는 3.85% 빨랐다. 두 번 모두 FP32 그래프 p99는 기존 대비 4쌍 중 2승에 그쳤다. 꼬리 지연 개선이나 실시간 보장, 다른 CPU 및 FFTW 계획의 성능은 확인되지 않았다.

## 재현

저장소 루트에서 아래 명령으로 두 원본의 해시, 검증 항목과 62행씩의 표를 확인할 수 있다. 첫 원본은 수집 당시 그대로 두었다. 첫 수집기에서 프레임 비교 대상을 FFTW로 잘못 표시했던 CSV 열을 NumPy로 고친 뒤 두 표를 같은 방식으로 산출했다.

```sh
python3 -B benchmarks/fft-competition-20261227/verify.py
python3 -B tools/benchmark_fft_competition.py --verify benchmarks/fft-competition-20261227/raw.json.gz \
    --require-faster-than numpy fftw > /tmp/fft-replay.csv
```

새 측정은 Linux, NumPy 2 이상, AXON Python 빌드와 사용 가능한 CPU 번호를 지정한다.
아래 예에서 `build-before`는 동일한 설정으로 두 FFT 파일만 기준 코드로 빌드한 디렉터리다.
`--baseline`, `--signal`, `--fftw-prefix`는 각각 생략할 수 있다.
FFTW 개발 파일은 독립 측정 실행 파일에만 필요하다.

```sh
cmake -S . -B build-after -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_PYTHON=ON \
    -DAXON_WITH_LOCAL=ON -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=OFF -DAXON_WITH_CUDA=OFF
cmake --build build-after --target axon_python axon_math
python3 -B tools/benchmark_fft_competition.py --measure new.json.gz --cpu 24 \
    --build build-after --baseline build-before --signal --fftw-prefix /usr > new.csv
```

`--require-faster-than`은 지목한 상대의 모든 행에서 짝별 비율 중앙값이 1 미만이고
과반수 승리일 때만 통과한다. 비교 대상이 빠져도 실패한다. 두 원본에서
`numpy fftw`는 통과하고 `baseline`은 위 프레임 결과 때문에 실패한다.
