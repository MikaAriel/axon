# 하드웨어별 실시간 주기 시험

[프로파일 목록과 원본](INDEX.md) · [측정·검증 도구](../../tools/rt_scaling.py) · [주기 연산 코드](../../tests/periodic_bench.cpp) · [호스트 배치 검사](../../docs/rt-slots.ko.md#kvm-시험의-물리-코어-중복-검사)

이 프로파일은 Linux PREEMPT_RT에서 **독립적인 1kHz 작업을 몇 개까지 동시에 처리했는지** 기록한다. 단일 행렬곱의 스레드 수를 늘리는 실험이나 최대 처리량 측정에는 별도 시험이 필요하다. 기록을 추가해도 AXON의 실행 설정과 자동 보정 캐시는 바뀌지 않는다.

## 첫 측정 · 2026-12-26 UTC

VM 213에서 Debian 13 PREEMPT_RT `6.12.122+deb13-rt-amd64`, Xeon E5-2696 v4, 4 vCPU, GCC 14.2 Release로 측정했다. VM에 제공한 CPU 수는 그대로 두고 동시에 일하는 작업자를 1~4개로 늘렸다. 호스트 관리 연결이 만료돼 물리 코어 배치를 검증하지 못했다. 이 결과는 게스트에서 확인한 자료로 분류한다.

| 동시 작업자 | 조건별 예정 횟수 | p99.9 µs · 0 / 100µs 조기 기상 | CPU 사용률 % · 0 / 100µs 조기 기상 |
|---:|---:|---:|---:|
| 1 | 40,000 | 104.166 / 27.531 | 3.09 / 10.34 |
| 2 | 80,000 | 101.853 / 53.461 | 6.17 / 18.94 |
| 3 | 120,000 | 139.989 / 46.187 | 10.02 / 29.17 |
| 4 | 160,000 | 142.871 / 48.697 | 13.21 / 39.04 |

두 조건 합계 800,000주기에서 기한 누락과 측정 중 페이지 폴트는 없었다. 작업자 4개에서 최대 지연은 조기 기상을 끄면 849.833µs, 100µs 일찍 깨우면 200.832µs였다. 후자가 CPU를 더 썼다. 작업자 2개에서는 최대 지연이 각각 205.698µs와 330.489µs로 순서가 뒤집혔다. CPU 사용률만으로 전력 소비를 판단할 수 없다.

두 시험의 벤치마크, 진단 도구와 수학 라이브러리 바이너리 해시는 일치한다. [100µs 조건](xeon-e5-2696-v4-kvm-debian13-rt/20261226T145623Z.json)을 먼저 실행하고 [0µs 조건](xeon-e5-2696-v4-kvm-debian13-rt/20261226T145945Z.json)을 이어서 실행했다. 첫 수집은 시작 전에 기본 `axon_profile`을 호출했고 두 번째부터는 자동 보정을 생략하는 `--inspect`로 정보를 읽었다. 수집 순서와 호스트 부하가 달라질 수 있어 다른 장비에서는 다시 측정한다.

## 측정 단위

- 작업자 한 개는 지정한 논리 CPU에 주기 스레드 하나를 고정한 프로세스다. 각자 준비한 직렬 256×256 FP32 GEMV를 100회 예열하고 1ms마다 한 번 실행한다. 모든 작업자가 같은 `CLOCK_MONOTONIC` 기준 시각에 맞춰 첫 주기를 예약한다. 지정 시각까지 준비하지 못하거나 PREEMPT_RT, FIFO, 현재 매핑 잠금에 실패하면 그 시험을 완료로 기록하지 않는다.
- 기한은 각 주기의 예정 시각부터 계산 완료까지 1ms 미만이다. 256개 원소가 정답과 일치하는지 별도로 확인한다. **건너뛴 주기 + 시작 전 만료 + 늦은 완료**를 모두 누락으로 센다. 처리 결과가 있는 주기만 지연 분포에 포함된다. p99.9는 작업자별·구간별 p99.9 중 가장 큰 값이다.
- 기본값은 작업자당 10,000주기, FIFO 50, 100µs 조기 기상이다. 조기 기상은 주기 시작 직전까지 CPU로 대기하며 `--guard-us 0`으로 끌 수 있다. CPU 사용률은 해당 작업자 수에서 모든 프로세스의 측정 CPU 시간을 예정한 구간 길이의 합으로 나눈 값이다. 논리 CPU 한 개를 계속 쓰면 100%이며 여러 개를 쓰면 100%를 넘을 수 있다.
- 기본적으로 선택한 CPU 수만큼 회차를 반복한다. 매회 시작 CPU를 한 칸씩 순환하고 작업자 수를 오름차순과 내림차순으로 번갈아 측정한다. CPU 4개라면 각 작업자 수에서 CPU별 참여 횟수가 같다. 16구간의 측정 시간은 총 160초이고, 작업자별 예정 횟수의 합은 400,000회다. 구간 사이에 준비 시간이 있다.
- 별도 통신·CPU 부하를 주입하지 않는다. OS 작업, IRQ, 다른 VM의 영향은 남을 수 있다. [CPU 및 mTLS 동시 부하 시험](../host-isolation.ko.md)과 서로 다른 조건이다. 누락 0건은 관측한 구간에서의 결과다.

## 새 장비에 프로파일 추가

아래 예시는 AXON 소스 루트에서 실행한다. CPU 번호와 `target`은 해당 장비에 맞게 지정한다. 다른 보드나 커널 구성은 새 이름을 쓰고 같은 조건을 반복할 때는 같은 폴더에 새로운 시각으로 추가한다. CPU 4개 미만에서는 `--cpus` 목록을 줄인다. Python 3와 C++23 빌드 환경, 시험 계정에 필요한 FIFO 우선순위와 메모리 잠금 한도가 필요하다.

```bash
cmake -S . -B build-rt -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DAXON_WITH_BULK=OFF -DAXON_WITH_LOCAL=OFF -DAXON_WITH_RUNTIME_C=OFF \
  -DAXON_WITH_TBB=OFF -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF
cmake --build build-rt --parallel 2 --target axon_periodic_bench axon_profile axon_rt_profile
build-rt/axon_rt_profile

target=pi5-debian-rt
root=benchmarks/rt-scaling
file="$root/$target/$(date -u +%Y%m%dT%H%M%SZ).json"
python3 tools/rt_scaling.py run build-rt "$file" --target "$target" --cpus 0,1,2,3
python3 tools/rt_scaling.py check "$file"
python3 tools/rt_scaling.py index "$root"
python3 tools/rt_scaling.py index "$root" --check
git add -- "$file" "$root/INDEX.md"
```

장비에서 실행 파일과 Python 도구만 사용했다면 생성한 JSON을 저장소의 같은 상대 경로로 옮긴 다음 목록을 갱신한다. 실행기는 기존 결과를 덮어쓰지 않는다. 중단 시 남은 `.partial`은 완료된 프로파일 목록에 들어가지 않는다. 준비가 오래 걸리는 보드는 `--lead-ms 3000`으로 시작 여유를 늘릴 수 있다. CPU가 많은 서버에서는 `--counts 1,2,4,8 --rounds 4`처럼 선택해 시험 시간을 제한할 수 있다. 전체 CPU 수보다 회차가 적으면 일부 조건의 CPU별 참여 횟수가 달라진다.

## 정사각 행렬곱 주기 시험

기존 GEMV 프로파일은 1ms 주기를 유지한다. GEMM은 `--gemm 16|32|64`, `--precision 32|64`, `--period-us`로 행렬 한 변의 길이와 정밀도, 주기를 지정한다. 연산 종류와 형상, 정밀도, 주기가 작업 ID에 들어간다. 각 주기에는 입력을 일부 바꾸고 계산 완료 시각을 기록한 뒤 출력 전체를 검사한다. 검증 시간에 다음 주기를 놓치면 누락에 포함된다.

```bash
# 일반 Linux에서 진단할 때는 별도 파일에 저장한다.
build-rt/axon_periodic_bench --gemm 16 --precision 32 --iterations 10000 \
  --period-us 1000 --guard-us 100 > linux-gemm16.json

# PREEMPT_RT에서 CPU 하나를 사용하는 엄격한 시험
target=board-debian-rt
file="benchmarks/rt-scaling/$target/$(date -u +%Y%m%dT%H%M%SZ)-gemm16.json"
python3 tools/rt_scaling.py run build-rt "$file" --target "$target" --cpus 0 \
  --gemm 16 --precision 32 --period-us 1000 --strict
```

수집기의 `--strict`는 모든 구간에서 기한 누락, 페이지 폴트, 측정 중 C++ `new` 호출이 각각 0이어야 통과한다. 실패한 구간의 로그는 `.partial`에 남긴다. `cpp_allocations`는 직접 호출한 `malloc`이나 외부 라이브러리의 전용 할당을 감지하지 않는다. 실행 파일을 직접 호출할 때 RT 환경까지 검사하려면 `--require-rt --fifo 50 --lock`을 함께 쓴다. 단일 CPU의 `--slot`은 종료 코드 77로 건너뛴다.

## 기록과 검증 범위

`axon.rt-scaling.v1`에는 장비와 커널 정보, 보이는 CPU와 SMT 구성, 지원 명령어, 수학 라이브러리 빌드 ID·진단 경로, 실행 파일 SHA-256, 실행 조건과 구간별 작업자 원본을 보관한다. 수집기는 실제 고정 CPU와 공통 시작 시각, 기한 집계, 검증 수, 지연 분위수와 구간 순서를 확인한다. 목록 생성 시 원본으로 요약을 다시 계산한다. 검증 명령의 성공은 기록의 일관성을 뜻하며 누락이 있는 결과도 보존한다.

일반 수집의 `host_placement`는 `null`이다. 게스트의 토폴로지와 실행 CPU만으로 호스트 물리 코어 분리를 입증할 수 없다. VM의 고정 배치 검증에는 호스트 측 감시 기록이 필요하다. 별도로 수행한 배치 시험을 이번 측정의 증거로 재사용하지 않는다. 장비 이름에는 호스트 주소나 로그인 정보를 넣지 않는다.
