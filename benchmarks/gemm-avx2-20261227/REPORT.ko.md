# AVX2/FMA 대형 행렬곱

2026-12-27 · [첫 측정](summary.csv) · [원자료](runs.json) · [반복 측정](repeat.csv) · [반복 원자료](repeat.json) · [측정과 집계 코드](paired.py)

두 번의 독립 프로세스 실행에서 변경 대상 22개 조건 모두 기존 AXON보다 중앙값이 짧았다. 기존 시간과 변경 후 시간의 비율은 1.27~2.36배였다. 개별 짝 비교에서는 528회 중 527회가 개선됐다. NumPy와 비교하면 첫 실행의 256³ FP64만 중앙값이 0.23% 짧았고 반복 실행에서는 0.39% 길었다. **NumPy에 대한 일관된 우위는 확인되지 않았다.**

| 조건 | 기존 AXON (ms) | 변경 후 (ms) | NumPy (ms) | NumPy 대비 시간 증가 |
| --- | ---: | ---: | ---: | ---: |
| 512³ FP32 | 7.751 / 7.523 | 4.952 / 4.925 | 4.780 / 4.612 | 3.59% / 6.79% |
| 512³ FP64 | 19.698 / 20.365 | 10.382 / 11.722 | 10.017 / 10.278 | 3.65% / 14.04% |
| 1024³ FP32 | 74.633 / 67.672 | 39.997 / 37.178 | 36.802 / 35.240 | 8.68% / 5.50% |
| 1024³ FP64 | 192.763 / 157.796 | 101.206 / 83.361 | 81.351 / 75.248 | 24.41% / 10.78% |

각 칸은 첫 실행과 반복 실행 순서다. 같은 기기에서 얻은 결과이며 서로 다른 하드웨어 표본은 한 개다. 128³과 255³의 네 가지 대조 조건은 새 커널을 쓰지 않아 위의 집계에서 제외했다. 두 CSV는 대조 조건을 포함한다.

## 구현

AXON 내장 CPU 행렬곱에서 AVX2와 FMA를 모두 쓸 수 있고 M, N, K가 각각 256 이상이면 B의 256행에서 행당 64바이트씩 연속으로 모은다. 이런 묶음을 최대 두 개씩 준비하고 A 여섯 행에서 재사용한다. 한 묶음에서 FP32는 6×16, FP64는 6×8개 출력을 YMM 레지스터 12개의 독립적인 누산으로 계산한다. 각 결과의 K 순서와 마지막 불완전한 벡터의 비융합 연산을 유지한다.

C는 전체가 덮어써지는 연속 출력이며 두 입력과 겹치지 않는다는 API 계약을 이용한다. 아직 계산하지 않은 C 끝부분에 32 KiB를 64바이트 경계로 맞춰 빌린다. 임시 영역에 걸친 행과 그 앞의 불완전한 여섯 행 묶음은 기존 방식으로 마지막에 계산한다. 입력끼리는 겹쳐도 된다. 힙 할당, 스레드별 저장소, 추가 풀 예약이 없다. 공개 API와 경로명 `avx2_fma`를 유지한다. AVX-512, NEON, 외부 BLAS, 별도 패널 실행과 128³은 이 변경의 적용 범위 밖이다.

## 측정 범위

- Xeon E5-2696 v4 KVM 게스트의 vCPU 7에 프로세스를 고정했다. 호스트 주파수와 배경 부하는 통제하지 않았다. 두 측정 중 다른 빌드 작업이 있었다. 물리 코어 독점이나 캐시 미스 감소량은 확인하지 않았다.
- GCC 13.3 Release, x86-64 portable, `-O3 -fno-fast-math -ffp-contract=off`를 사용했다. AVX-512 후보도 컴파일했으며 두 라이브러리의 실제 AUTO 경로가 모두 `avx2_fma`인지 확인했다.
- Python 3.12.3에서 두 버전의 C API를 `ctypes`로 호출하고 NumPy 2.5.1의 `np.matmul(a, b, out=c)`와 비교했다. NumPy는 OpenBLAS 0.3.33.112.0 Haswell, 1스레드다. 입력과 출력은 64바이트 정렬 연속 메모리이며 세 경로가 같은 배열을 쓴다. C API 입력 검증과 매 호출 패킹 시간은 포함한다. 라이브러리 로딩, 배열 준비, 결과 검증은 제외한다. 이 비교로 Python 확장 전체나 실시간 지연의 상한을 평가할 수 없다.
- 각 경로를 한 번 예열한 뒤 세 경로의 모든 순열을 두 번 사용했다. `timings_ns`의 한 행은 항상 변경 전, 변경 후, NumPy 순서다. 실제 실행 순서는 `orders`에 저장했다. 13개 형상 × 2개 정밀도 × 12회 × 3경로로 936개 시간을 얻었다. 결과표는 경로별 중앙값이다. `after_vs_numpy_time_pct`의 양수는 AXON의 소요 시간이 더 길다는 뜻이다.
- 각 실행 전 C를 NaN으로 채웠고 매번 결과 전체를 FP64 참조와 대조했다. 입력은 −3부터 3까지의 정수여서 시험 범위에서 모든 부분합을 FP32와 FP64로 정확히 나타낼 수 있다. 별도 `axon_matmul_test`에서 256·267·279 크기의 분수 입력, 입력 공유, 행 패딩, 보호 페이지, 비정렬 출력, 나머지 행·열과 K 경계를 검사했다. GCC Release와 ASan+UBSan 빌드에서 통과했다.

## 결과 검산

```bash
cd benchmarks/gemm-avx2-20261227
sha256sum -c SHA256SUMS
python3 -ISB paired.py runs.json | cmp - summary.csv
python3 -ISB paired.py repeat.json | cmp - repeat.csv
```

## 새 측정

같은 소스에서 해당 변경만 제거해 대조군을 만든다. 아래 명령은 이 기록과 함께 배포한 AXON 트리에서 실행한다. 두 빌드에 같은 컴파일러를 사용한다. Python 확장 빌드를 생략해도 C 수학 라이브러리의 빌드 ID는 동일하다. 측정에는 NumPy와 threadpoolctl이 필요하다. CPU 번호는 환경에 맞게 바꾼다.

```bash
set -eu
T=$(mktemp -d)
mkdir "$T/before"
cp -r CMakeLists.txt src cmake include proto tests tools python "$T/before/"
python3 - "$T/before/src/matmul_simd.inc" <<'PY'
import hashlib, sys
from pathlib import Path
path = Path(sys.argv[1])
s = path.read_text()
a = s.index("#if defined(AXON_MM_AVX2) && !defined(AXON_MM_ZMM)\n// Build two")
b = s.index("template<class T, size_t rows = 4>", a)
c = s.index("    size_t first_row = 0;", b)
d = s.index("    // Reuse up to 16 KiB", c)
old = (s[:a] + s[b:c] + s[d:]).replace("size_t i = first_row;", "size_t i = 0;")
assert hashlib.sha256(old.encode()).hexdigest() == "c8623c9c65bd9c4db6d584e4fbd24a1e03c58cb09d978c2cf1d0acbcbc9eaab8"
path.write_text(old)
PY
for name in before after; do
    source=.
    if [ "$name" = before ]; then source="$T/before"; fi
    cmake -S "$source" -B "$T/build-$name" -DCMAKE_BUILD_TYPE=Release \
        -DAXON_WITH_BULK=OFF -DAXON_WITH_TBB=OFF -DAXON_WITH_LOCAL=ON \
        -DAXON_WITH_AVX512=ON -DAXON_WITH_PYTHON=OFF -DBUILD_TESTING=ON
    cmake --build "$T/build-$name" --target axon_matmul_test -j 4
    taskset -c 7 "$T/build-$name/axon_matmul_test"
done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
tool=benchmarks/gemm-avx2-20261227/paired.py
taskset -c 7 python3 "$tool" "$T/build-before/libaxon_math.so" \
    "$T/build-after/libaxon_math.so" > "$T/runs.json"
python3 "$tool" "$T/runs.json" > "$T/summary.csv"
cat "$T/summary.csv"
```
