# CPU ↔ GPU 슬롯 전송 실측

측정 커밋은 `8b30834ffdab62495635872fec54fe1c734fd096`이며 CPU 개발 브랜치 `c0e115f`에서 분기했다.
[구현과 사용법](../../docs/pcie-copy.ko.md) · [환경과 실행 파일 해시](environment.json) · [기본 비교](raw.csv) · [12.8 별도 비교](batch.csv) · [보조 측정](reference/)

실험용 C++ 슬롯에서 같은 입력 집합, 출력 규약, 스트림과 완료 조건으로 전송 방식만 바꿨다.
staged는 일반 메모리와 pinned 사이의 CPU 복사를 포함하고 pinned는 생산자가 pinned 영역에 직접 쓰는 조건이다.
기존 엔진의 DMA 호출 방식을 대조군으로 사용했다. 엔진 전체의 포인터 검증과 경합 정책, Python 호출,
실제 모델의 계산, 과거 버전과의 응용 프로그램 단위 비교는 측정 범위 밖이다.
자동 경로, 기본 프로파일, CUDA 전송 타일 정책은 그대로다.

## 조건과 결과

| 장치 | CC | 확인한 링크 | CPU · NUMA | 헤더 · 드라이버 | 시험 경로 |
|---|---|---|---|---|---|
| RTX PRO 4000 Blackwell | 12.0 | Gen5 ×16 | Xeon w3-2423 · 0 | 12.6 · 620.73.04 | GDRCopy 및 WC 3종, 별도 12.8 batch |
| RTX A4000 | 8.6 | Gen4 ×8 | 같은 CPU · 0 | 12.6 · 620.73.04 | GDRCopy 및 WC 3종 |
| RTX 2080 Ti | 7.5 | Gen3 ×16 | E5-2696 v4 VM · 위치 불명 | 12.6 · 595.91.07 | staged, pinned, mapped |
| DGX Spark GB10 | 12.1 | 통합 메모리 | Arm · 단일 노드 | 13.0 · 580.196.07 | mapped, batch 등 |

링크는 기능 검사 직후의 스냅샷이다. 유휴 시 Gen1까지 내렸다. 각 장치의 접근 전 GPU 사용률은 0%였고
컴퓨팅 사용자와 활성 디스플레이가 없는 장치만 선택했다. RTX 6000은 접속 경로가 없어 미측정이다.
사용 중인 V100과 화면 출력이 활성화된 다른 A4000은 제외했다. 모든 시스템이 단일 NUMA 노드여서
근거리·원거리 비교는 미측정이다. 2080 Ti의 물리 호스트 배치와 GB10의 물리 PCIe 대역폭도 판정하지 않았다.

### H2D와 GPU 소비 완료

단독 모드의 µs다. 각 셀은 p50 / p99다. 비교 기준은 사전 할당 pinned DMA다.

| 장치 | 크기 | pinned | GDRCopy | p50 단축 | GDR p99.9 / 최대 |
|---|---:|---:|---:|---:|---:|
| A4000 | 4 KiB | 5.756 / 6.477 | 4.851 / 5.248 | 15.72% | 10.673 / 11.992 |
| A4000 | 64 KiB | 16.408 / 18.407 | 10.048 / 10.988 | 38.76% | 17.723 / 17.723 |
| Blackwell | 64 B | 5.105 / 8.762 | 5.106 / 7.076 | −0.02% | 9.038 / 21.535 |
| Blackwell | 4 KiB | 5.519 / 9.034 | 5.315 / 7.493 | 3.70% | 9.929 / 12.454 |
| Blackwell | 64 KiB | 10.504 / 19.564 | 7.568 / 12.554 | 27.95% | 15.023 / 15.023 |

- GDRCopy가 **세 프로세스 각각**에서 pinned보다 p50과 p99가 모두 짧은 H2D 조건은 A4000 8/8,
  Blackwell 5/8이다. Blackwell은 시험한 256B~64KiB 다섯 크기에서만 통과했다.
  같은 기준으로 ping은 A4000 2/8, Blackwell 1/8이었다. 1KiB A4000 H2D 최대는 12.367→62.261µs로 악화됐다.
- 4KiB H2D에서 A4000의 스레드 CPU 시간 p50은 6.001→5.091µs, 논리 처리율은 0.712→0.844GB/s다.
  Blackwell은 5.766→5.561µs, 0.742→0.771GB/s다. staged 완료 p50은 각각 5.775µs와 5.545µs다.
  독립 스트림에 256KiB H2D를 함께 제출하면 pinned/GDR 완료 p50은 각각 12.514/8.099µs와 10.587/7.914µs였다.
- 별도 도구 copylat의 Blackwell 4KiB GDR 쓰기 중앙값은 0.243µs다. AXON에서 CUDA 이벤트 기록까지의
  제출 중앙값은 1.692µs, GPU가 전부 읽고 이벤트가 완료될 때까지는 5.315µs다. 세 측정의 종료 지점이 다르다.
- 4KiB에서 GDRCopy / AVX2 / AVX-512 / MOVDIR64B 완료 p50은 A4000에서 4.851 / 4.839 / 4.839 / 4.827µs,
  Blackwell에서 5.315 / 5.300 / 5.302 / 5.289µs였다. 64B~64KiB 단독 H2D에서 수동 ISA와 라이브러리의
  차이는 각 크기에서 1% 미만이었다. 수동 ISA를 자동 선택할 근거가 약하다.
- 슬롯 전체 준비 중앙값은 A4000 166.373ms, Blackwell 170.910ms였다. 그중 GDR 준비 중앙값은 129.522µs,
  137.828µs였다. 준비와 4KiB 첫 완료의 합산 중앙값은 A4000 pinned/GDR 약 166.248/166.378ms,
  Blackwell 약 170.780/170.915ms다. 4KiB p50 차이로 추가 준비비만 나누면 약 144회와 676회가 필요하다.
  이는 고정 비용을 나눈 추정치다. 독립적인 전체 애플리케이션 손익분기 실측은 없다.

### 왕복과 D2H

단독 4MiB 항등 연산 완료 p50, 단위 µs. mapped ping은 GPU가 호스트에서 읽고 결과를 호스트에 직접 쓴다.
DMA ping의 두 전송과 장치 내 별도 결과 버퍼 사용을 줄이는 효과가 포함된다.

| 장치 | staged 왕복 | pinned 왕복 | mapped 왕복 | pinned D2H | mapped D2H |
|---|---:|---:|---:|---:|---:|
| Blackwell | 940.822 | 188.692 | 131.653 | 78.753 | 89.567 |
| A4000 | 1433.530 | 687.356 | 467.770 | 323.716 | 328.595 |
| 2080 Ti | 1734.560 | 718.619 | 472.818 | 325.804 | 331.988 |
| GB10 통합 메모리 | 499.775 | 166.879 | 43.616 | 76.896 | 30.528 |

외장 GPU 세 장의 4MiB D2H는 pinned DMA가 빨랐다. 단일 접근 왕복의 이득을 메모리 반복 접근이나
일반 D2H에 적용하지 않는다. 별도 12.8 Blackwell 빌드에서 batch가 단독 33조건 중 1조건에서만
세 번 모두 두 지표를 개선했다. 4MiB 왕복 186.164→179.401µs이며 같은 빌드의 mapped는 131.791µs였다.
GB10의 batch는 0/33이었다. 한 메시지 분할 결과이며 독립 메시지 여러 개를 묶는 비용은 별도 과제다.

## 표본과 재현

[수집기](../../tests/pcie_bench.cpp)는 크기마다 경로 순서를 순환하고 동일한 입력 집합의 시작 위치를 달리한다.
매번 결과 전체와 경로·바이트 카운터를 확인한다. H2D는 슬롯의 장치 결과로 복사하는 GPU 소비 커널까지,
D2H는 미리 채운 장치 입력에서 호스트까지, ping은 소비와 왕복까지 측정한다.
mapped D2H는 GPU가 직접 쓴다. 입력 생성·D2H 사전 주입·H2D 검증용 회수와 비교는 측정에서 제외한다.
실제 응용 콜백은 회전 시험으로 검증했고 지연 표는 기본 항등 커널 기준이다.

- 30개 독립 프로세스, 단일 부팅 환경, CPU 4 고정, 단일 호출 스레드, nice 19.
  [raw](raw/) 1,541,568개와 [batch](batch/) 357,120개 정상 반복, 별도 첫 표본 2,550개를 합쳐
  **1,901,238건**이다. 같은 장치에서 별도 빌드의 수치를 섞지 않는다.
- JSONL 첫 줄은 환경과 준비 시간이다. 이후 `samples`는 이벤트 기록 반환까지, 완료까지, 스레드 CPU 시간 순의 ns다.
  앞 두 값은 컨텍스트 진입 후부터 잰다. CPU 시간은 컨텍스트·경쟁 스트림 처리까지 포함한다.
  mixed는 별도 버퍼와 스트림에서 256KiB H2D 한 건을 측정 직전에 제출한다. 실제 동시 실행이나 지속 포화는 보장되지 않는다.
- 첫 표본을 경로별로 분리한 뒤 세 세션을 합쳐 nearest-rank로 계산한다. 4B~16KiB는 3,072개,
  64·256KiB는 768개, 1·4MiB는 192개다. 1,000개 미만에서는 p99.9가 최댓값이다.
  `wins_vs_pinned`는 세션별 비교를 통과한 횟수다. 작은 차이에 대한 통계적 유의성이나 실시간 보장은 없다.
- 준비는 CUDA 초기화, 컨텍스트, 모듈, 슬롯과 선택한 GDR 준비까지다. `setup_first_p50_ns`는
  공용 슬롯 준비와 각 경로의 첫 표본 합계의 중앙값이다. GDR을 쓰지 않는 행에서는 GDR 준비 구간만 뺐다.
  같은 프로세스에서 앞서 실행된 경로의 캐시 영향이 남는다. 처리율은 논리 바이트를 완료 p50으로 나눴고 왕복은 두 배다.

저장 자료만 검증할 때 저장소 루트에서 다음을 실행한다.

```sh
set -eu
d=benchmarks/pcie-20261228
(cd "$d" && sha256sum -c SHA256SUMS)
for group in raw batch; do
  python3 -B tools/verify_pcie.py "$d/$group" | cmp - "$d/$group.csv"
done
```

오프라인 검증기는 헤더, 지원 경로, 표본 수와 집계 일치 여부를 확인한다. 실제 바이트 검증은 수집 시 수행한다.
GPU를 다시 실행하려면 전용 유휴 장치만 선택하고 [빌드 안내](../../docs/pcie-copy.ko.md)를 따른다.
측정 바이너리는 아래와 같이 빌드했다. CUDA 12.6, 별도 12.8.90 헤더 또는 Spark의 13.0 헤더를 쓴다.
GDR 실험은 NVIDIA [v2.7](https://github.com/NVIDIA/gdrcopy/tree/v2.7)의 src 디렉터리에서
`make GDRAPI_ARCH=X86 lib`만 실행했다. DMA-BUF를 지원하는 13.3 이상 드라이버가 필요하다.
GDR 미사용 빌드는 아래 코드에서 GDR 관련 옵션과 환경 변수만 생략한다.

```bash
set -euo pipefail
flags=(-O2 -std=c++23 -Iinclude -I"$CUDA_INCLUDE" -Wall -Wextra -Wpedantic -Werror
       -DAXON_WITH_CUDA_BATCH_COPY=1 -DAXON_WITH_GDRCOPY=1 -I"$GDR/include")
g++ "${flags[@]}" -c src/pcie.cpp -o pcie.o
g++ "${flags[@]}" pcie.o tests/pcie_bench.cpp -L"$GDR/src" -lgdrapi -l:libcuda.so.1 -o bench
g++ "${flags[@]}" pcie.o tests/pcie_faults.cpp -L"$GDR/src" -lgdrapi \
    -Wl,--wrap=cuEventRecord -l:libcuda.so.1 -o faults
export GDRCOPY_USE_DMABUF_MMAP=1 LD_LIBRARY_PATH="$GDR/src"
export CUDA_VISIBLE_DEVICES="${IDLE_GPU_UUID:?select an isolated GPU}"
for tool in bench faults; do nice -n 19 taskset -c 4 "./$tool" --check; done
mkdir -p measurements
for mode in solo mixed; do
  for session in 1 2 3; do
    nice -n 19 taskset -c 4 ./bench --run "$session" "$mode" | gzip -n >"measurements/$mode-$session.jsonl.gz"
  done
done
python3 tools/verify_pcie.py measurements
```

[공식 도구 자료](reference/)는 같은 버전의 common.cpp와 copylat.cpp, copybw.cpp를 빌드해 별도 수집했다.
옵션은 각각 `-s 65536 -d 0 -w 256 -r 16 -R 3 -c`와 `-s 65536 -d 0 -w 256 -r 16 -l -c 65536`이다.
도구가 쓰기 반복 수를 300으로 올렸다. 주소·버스 식별 줄과 줄 끝 공백은 제거했다.
nvbandwidth와 gdrcopy_pplat은 준비돼 있지 않아 미측정이다. AXON ping은 지속 실행 GPU 폴링 시험과 구별된다.

CPU CTest 110건, WC·모의 GDR ASan/UBSan 누수 검사, 네 장치의 바이트 경계·오류 주입 시험,
GB10의 기존 CUDA 엔진·파이프라인·배열 그래프 회귀를 통과했다. 실제 권한 거부, GPU 유실과
커널 모듈 기반 gdrdrv는 모의 오류 또는 미측정이다. 드라이버·커널·PCI 설정 변경이나 서비스 배포는 없었다.
