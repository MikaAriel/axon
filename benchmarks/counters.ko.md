# AXON의 Linux CPU 성능 카운터

빌드한 장치에서 [측정 도구](../tools/counters.cpp)를 실행한다. Bulk 통신이나 관리자 권한을 요구하지 않는다. 커널이 하드웨어 카운터 접근을 거부해도 작업과 경과 시간 측정은 진행된다. 이 도구는 시스템 설정을 바꾸지 않는다.

```bash
cmake -S . -B build-board -DCMAKE_BUILD_TYPE=Release -DAXON_WITH_BULK=OFF -DBUILD_TESTING=ON
cmake --build build-board --target axon_counters axon_counters_test --parallel 1
./build-board/axon_counters_test
./build-board/axon_counters --iterations 4096 > counters.csv
./build-board/axon_counters --workload math --kernel baseline --columns 256
./build-board/axon_counters --workload local --bytes 1024 --simultaneous 8 --iterations 4096
```

기본 실행은 네 작업을 같은 스레드에서 차례로 잰다. 표본 간 CPU 이동을 줄이려면 측정할 장치의 허용 CPU 번호를 확인하고 `taskset`으로 실행할 수 있다. 작업을 비교할 때는 각 작업을 별도 프로세스로 여러 번 실행하고 순서를 바꾼다.

| 작업 | 한 번의 반복 |
|---|---|
| `math` | 8행의 연속된 64비트 정수 데이터에 `fill_forward` 적용. 기본 열 수는 256이고 기본 커널은 `math::preferred()`가 정한다. `--kernel baseline`, `avx2`, `neon` 중 명시한 커널을 사용할 수 없으면 실패한다. |
| `heap` | 힙에 프레임을 생성하고 한꺼번에 보유한 뒤 검사하고 반환한다. |
| `pool` | 같은 작업에서 사전 할당한 공유 풀을 사용한다. |
| `local` | 같은 작업에서 현재 스레드에 귀속된 풀을 사용한다. |

프레임 작업은 기본 1,024바이트짜리 8개를 동시에 보유한다. 매 반복마다 앞쪽과 뒤쪽 절반을 번갈아 기록하고 초기화된 나머지 영역의 경계를 확인한다. 64바이트 간격으로 값을 더해 검증한다. 실제 스레드 간 반환이나 통신은 포함하지 않는다. 풀 생성과 예열은 모두 측정 전에 마친다.

## 하드웨어 카운터 없이 접근 지연 측정

```bash
build-board/axon_counters --workload chase --no-pmu --iterations 65536 > chase.csv
```

`chase`는 메모리 영역을 2KiB부터 1MiB까지 두 배씩 늘리고, 포인터 크기부터 128바이트까지 간격을 바꾼다. 선택한 주소 전체를 하나의 고리로 연결한다. `linear`는 주소순으로, `shuffled`는 고정 시드로 섞은 순서대로 방문한다. 할당·순열 생성·한 바퀴 예열을 제외한 후 매번 직전 포인터에서 다음 주소를 읽는다. `iterations` 이상이 되는 최소 정수 바퀴를 측정하므로 실제 접근 수는 `accesses` 열을 사용한다. `working_set_bytes`는 고리를 배치한 영역의 크기다. 간격이 넓을 때 실제로 읽는 데이터량은 더 작다. `ns_per_access`에는 루프 비용도 포함된다. 지연 변화는 캐시·TLB·프리페치 후보를 찾는 단서이며, 이 값으로 캐시 적중률을 계산할 수 없다.

## 동시 측정할 이벤트 쌍

하드웨어 이벤트 수집이 허용되는 장치에서 실행한다. `axon_counters_test`는 기본적으로 합성 레코드와 시간 측정만 검증한다. `--pmu`를 주면 추가로 실제 이벤트 열기와 그룹 오류 처리도 시도한다.

```bash
build-board/axon_counters_test --pmu
build-board/axon_counters --workload gemm --precision 32 --columns 37 --iterations 100 --group cpu
build-board/axon_counters --workload gemm --precision 32 --columns 37 --iterations 100 --group l1d
```

`--group cpu`는 사이클·명령어, `--group l1d`는 L1D 접근·미스, `--group cache`는 일반 캐시 참조·미스를 하나의 [Linux 이벤트 그룹](https://www.man7.org/linux/man-pages/man2/perf_event_open.2.html)으로 요청한다. 각 명령은 별도 실행이다. 한 그룹의 두 행은 측정 구간과 시간 값을 공유한다. 그룹을 열거나 읽는 데 실패하면 두 행 모두 오류를 기록하고 측정 대상을 넓히지 않는다. `--group`과 `--no-pmu`는 동시에 사용할 수 없다.

그룹 모드에는 `group`, `scope`, `semantics`, `hint` 열이 추가된다. `user_thread`는 호출 스레드의 사용자 영역만 포함한다. 작업자 스레드가 수행하는 연산은 빠진다. `running_ns`가 0이거나 분모의 실측값이 0이면 비율을 계산하지 않는다. 서로 다른 장치의 같은 이벤트 이름도 집계 대상이 다를 수 있다.

[라즈베리파이 ARMv6 드라이버](https://raw.githubusercontent.com/raspberrypi/linux/rpi-6.18.y/drivers/perf/arm_v6_pmu.c)는 L1D 읽기와 쓰기에 같은 이벤트를 사용한다. ARMv6 커널에서는 `armv6_read_write`로 표시한다. 일반 캐시 이벤트나 [커널 영역을 제외하는 필터](https://raw.githubusercontent.com/raspberrypi/linux/rpi-6.18.y/drivers/perf/arm_pmu.c)를 지원하지 않을 수 있다. `EINVAL`의 진단 힌트는 확인할 후보이며 원인 판정은 아니다. 권한·필터를 바꾸는 재시도는 하지 않는다.

## 결과 읽기

CSV의 각 행은 한 작업의 카운터 한 종류다. `elapsed_ns`는 작업 전체의 벽시계 경과 시간이다. 같은 작업의 여섯 행은 한 번 실행한 결과이므로 시간을 합산하지 않는다. `operations`는 수학 작업의 호출 횟수 또는 처리한 총 프레임 수다. `--no-pmu`는 카운터를 열지 않고 작업당 한 행만 출력한다.

| `status` | 해석 |
|---|---|
| `counted` | 활성 기간 전체에 실제 카운트가 있다. 측정된 0도 포함한다. |
| `multiplexed` | 일부 시간만 측정됐다. `scaled`는 `raw × enabled_ns / running_ns` 추정값이다. |
| `unscheduled` | 실제로 카운터가 실행된 시간이 없다. |
| `denied` | 권한 또는 실행 환경이 접근을 거부했다. |
| `unsupported` | 시스템 호출이나 해당 이벤트를 사용할 수 없다. |
| `error` | 기타 실패로 `errno`를 확인해야 한다. |
| `disabled` | `--no-pmu`를 지정했다. |

실측값이 없으면 `raw`와 `scaled`가 비어 있다. 이 KVM 개발 환경에서는 네 작업의 여섯 이벤트가 모두 `denied`와 `errno=13`을 반환했다. 캐시 미스율은 이 결과로 알 수 없다.

[Linux perf_event_open](https://www.man7.org/linux/man-pages/man2/perf_event_open.2.html)으로 호출 스레드의 사용자 공간만 센다. 이벤트마다 별도 파일 디스크립터를 사용하므로 일부가 실패해도 나머지는 측정 가능하다. 각 이벤트의 시작·종료 시점이 조금씩 다르며, 카운터에는 측정 구간 경계의 사용자 공간 명령도 포함된다. 짧은 작업은 반복 수를 늘리고 `running_ns / enabled_ns` 비율을 확인한다.

`cycles`와 `instructions`는 CPU 주기와 완료된 명령어 수다. `cache-references`와 `cache-misses`의 대상 캐시와 집계 방식은 프로세서별로 다르다. L1 데이터 캐시 읽기에는 `L1-dcache-loads`와 `L1-dcache-load-misses`의 지원 여부와 장치별 의미를 확인한다. 풀의 `hits`는 빈 블록 재사용 횟수다. CPU 캐시 적중률은 별도 지표다.

선택적으로 도구를 `-DAXON_CACHEGRIND`와 Valgrind의 `cachegrind.h`로 컴파일하면 루프에 계측 시작·종료 마커가 들어간다. 이때 `valgrind --tool=cachegrind --cache-sim=yes --instr-at-start=no`에 단일 작업과 `--no-pmu`를 지정한다. 이 결과는 지정된 캐시 모형의 시뮬레이션이다.

## 베어메탈에서의 측정 · 2026-12-27

[Xeon w3-2423 측정 기록과 재현 방법](counters-xeon-w3-2423-20261227/README.md)에 AXON과 NumPy의 행렬곱, 최적화 전후 C API, 힙과 메모리 풀의 원자료를 정리했다. 사용자 영역의 하드웨어 이벤트 6개를 측정했다. 준비 비용을 포함한 Python 총시간은 별도 표에 표시했다.

## KVM에서의 모의 캐시 비교 · 2026-12-25

[실제 카운터 접근 결과](counters-kvm-20261225.csv) 24행 모두 권한 거부였다. 다음 수치는 별도로 [Cachegrind에서 모의 실행한 기록](cachegrind-kvm-20261225.csv)이다. D1 32 KiB, LL 512 KiB, 8-way, 64 B 라인으로 지정했다. 한 프로세스에 한 작업을 실행하고 예열과 보고를 제외했다. 프레임은 묶음당 8개씩 128묶음, 수학 연산은 8행씩 128회다. D1 미스는 읽기와 쓰기 미스의 합이다. 같은 입력 크기에서 결과 합계가 일치했다.

| 작업 | 기본 힙 | 공유 풀 | 전용 풀 |
|---|---:|---:|---:|
| 1 KiB 프레임 D1 미스 | 190 | 170 | 171 |
| 8 KiB 프레임 D1 미스 | 271,020 | 212,372 | 212,496 |

8 KiB 프레임에서 공유 풀 사용 시 모의 D1 미스가 약 21.6% 줄었다. 이때 8개 본문은 64 KiB여서 설정한 D1 용량을 초과한다. 2,945열 연산에서는 일반 C++에서 AVX2로 바꿨을 때 모의 명령 수가 24,154,641에서 5,998,353으로 감소했지만 D1 미스는 1,085,322에서 1,086,475로 소폭 늘었다. 실제 CPU의 캐시 적중률과 병목 원인은 권한이 허용되는 대상 장치에서 다시 확인해야 한다.

```bash
g++ -std=c++23 -O3 -DNDEBUG -DAXON_CACHEGRIND -Iinclude -pthread \
    tools/counters.cpp src/{counters,math,frame,pool}.cpp -o /tmp/axon-cg
measure_cache() {
    valgrind --tool=cachegrind --cache-sim=yes --instr-at-start=no \
        --I1=32768,8,64 --D1=32768,8,64 --LL=524288,8,64 \
        /tmp/axon-cg --no-pmu --iterations 128 "$@"
}
for mode in heap pool local; do
    for n in 1024 8192; do
        measure_cache --workload "$mode" --bytes "$n" --simultaneous 8
    done
done
for mode in baseline avx2; do
    for n in 256 2945; do
        measure_cache --workload math --kernel "$mode" --columns "$n"
    done
done
```
