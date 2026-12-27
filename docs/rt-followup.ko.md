# 주기 실행과 비실시간 작업자의 분리 시험

[주기 실행기](../tests/rt_followup_bench.cpp)는 1ms마다 AXON 내장 FP32 16×16 행렬곱을 계산하고 작은 요청을 [고정 슬롯](../include/axon/task/slot_worker.hpp)에 제출한다. 생산자는 이전 결과를 최대 슬롯 수만큼 확인하고 슬롯이 없으면 즉시 다음 주기로 진행한다. 각 프로세스의 일반 우선순위 작업자가 결과를 계산한다. CUDA를 선택하면 이 작업자가 GPU 계획을 준비하고 동기 실행한다. Python 실시간 정책과 운영 기본값은 그대로 유지된다.

## 빌드와 포화 시험

Linux에서 테스트를 켠 최상위 빌드를 사용한다. CUDA 시험에는 구성 시 `-DAXON_WITH_CUDA=ON`을 추가한다. CPU 번호는 실제 허용된 번호로 바꾼다.

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DAXON_WITH_BULK=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --target axon_rt_followup_bench
ctest --test-dir build -R '^rt_followup' --output-on-failure
python3 -B tools/rt_followup.py run --bench build/axon_rt_followup_bench \
  --cpus 1 --worker-cpu 0 --slots 1 --iterations 100 \
  --required --sim-delay-us 8000 --output backlog.json
python3 -B tools/rt_followup.py check backlog.json
```

필수 작업자 결과까지 검증하려면 실행 시 `--required`를 지정하고 검사에 `--require-joint --strict`를 추가한다. 기본 작업자는 CPU에서 두 배 연산을 모의한다. 위 예제는 지연을 주입해 누락을 의도적으로 발생시킨다. `check`는 기록과 계수의 일관성만 검사한다. 주기별 필수 조건은 `check --strict`로 별도 확인한다. GPU 실험에서는 지연 주입을 빼고 실행에 `--cuda 0`, 검증에 `--require-cuda`를 붙인다. CUDA 초기화나 계산에 실패하면 실험이 실패한다.

## RT 선별과 장시간 시험

```sh
python3 -B tools/rt_followup.py run --bench build/axon_rt_followup_bench \
  --target bare-metal --rt --cpus 1,2,3 --worker-cpu 0 \
  --iterations 10000 --load none --output screen.json
python3 -B tools/rt_followup.py check screen.json --strict
```

- `--rt`는 PREEMPT_RT, 생산자 FIFO 50과 메모리 잠금을 요구한다. 실행 계정에 충분한 실시간 우선순위 및 메모리 잠금 한도가 필요하다. 프로세스는 현재 매핑을 잠근 뒤 작업자를 예열한다. 이후 CUDA 드라이버의 모든 할당까지 잠겼다고 가정하지 않는다.
- 기본값은 한 블록마다 생산자 수를 1개부터 지정한 CPU 수까지 늘린다. 최대 4개이고 각 생산자의 별도 작업자 스레드는 모두 `--worker-cpu` 하나를 공유한다. 4 vCPU에서는 생산자를 최대 3개로 설정한다. 베어메탈에서는 SMT 형제도 서로 겹치지 않아야 한다.
- 선별을 통과한 조합에만 `--counts 3 --iterations 1800000`처럼 조건을 고정해 다시 실행한다. 1kHz에서 작업자당 30분이다. 새 출력 경로를 주고 `check --strict --long-run`으로 검증한다. 중단 시 파일 출력의 `.partial`은 완료한 블록까지만 담고 있다.
- Debian RT와 Ubuntu RT, VM과 베어메탈, 부하별 결과를 분리한다. `--load none|memory|network|cuda|mixed`는 시험자가 따로 건 부하의 이름이다. 재현 시 부하 명령과 실측 강도도 보관한다. 별도 진단 실행에서 timerlat과 osnoise로 원인을 좁힌다.

## 주기 중간에 회수하는 선택 기능

기본값 `--collect-us 0`은 주기 시작에만 확인한다. 1ms 주기에서 준비된 결과를 750µs 안에 소비해야 한다면 이 방식은 구조상 기한을 지킬 수 없다. 필요한 경우 [PeriodicTimer의 추가 기상](rt-slots.ko.md#다음-주기-전에-결과-회수)을 사용한다.

```sh
python3 -B tools/rt_followup.py run --bench build/axon_rt_followup_bench \
  --cpus 1,2,3 --counts 3 --worker-cpu 0 --target vm --rt --required \
  --period-us 1000 --guard-us 100 --freshness-us 750 --collect-us 300 \
  --iterations 10000 --output checkpoint.json
python3 -B tools/rt_followup.py check checkpoint.json --require-joint
```

미회수 요청이 있으면 CPU 계산과 제출을 마친 뒤 예정 시각에서 300µs가 지난 시점에 최대 슬롯 수만큼 한 번 더 확인한다. 작업자가 늦어도 기다리지 않는다. 다음 주기 시작의 회수와 마지막 주기 경계의 미완료 집계는 유지한다. `--collect-us`는 주기에서 가드를 뺀 값보다 작아야 한다. 신선도 기한과 같은 시각은 이미 지연이므로 그보다 충분히 앞선 시점을 측정한다.

| 필드 | 의미 |
|---|---|
| `checkpoint_checks` · `checkpoint_missed` | 중간 확인 수행 횟수와 가드 진입으로 중간 확인을 생략한 횟수 |
| `checkpoint_returns` · `checkpoint_fresh` | 그 확인에서 회수한 전체 완료와 신선한 유효 결과 수 |
| `checkpoint_over_guard` · `max_collect_ns` | 중간 확인이 다음 가드에 걸친 횟수와 해당 확인 루프의 최대 소요 시간 |
| `release_delay_ns` | 실제 기상 시각과 가장 최근 예정 시각의 차이 분포. 이전 주기 누락은 `skipped`에 별도 집계 |
| `producer_cpu_ns` | 측정 구간 생산자 스레드의 CPU 시계 경과량. 작업자와 다른 프로세스는 제외 |

추가 기상은 전력과 CPU 시간을 더 쓸 수 있다. `cpu_completion_ns`는 기존과 동일하게 계산과 제출이 끝난 순간까지다. 추가 확인이 늦어지면 뒤따르는 기상 지연과 주기 누락, 결과 신선도에 반영된다. [Debian RT 대조 측정](../benchmarks/rt-checkpoint-20261227/README.md)은 CPU 모의 작업자를 사용했다. [GPU 5장 비교](../benchmarks/rt-checkpoint-20261227/gpu/README.md)는 일반 Linux에서 CUDA 작업자를 사용했다.

## KVM 물리 배치

게스트에서 `--target vm`으로만 실행한 기록은 진단용이다. 엄격 검증에는 호스트에서 측정 명령 전체를 감싼다. 아래의 PID, 전체 vCPU 수, 게스트와 작업 경로를 실제 값으로 바꾼다. 호스트 도구는 QEMU 스레드의 `/proc`과 CPU 토폴로지에 대한 읽기 권한만 사용한다.

```sh
python3 -B tools/rt_followup.py guard --pid "$QEMU_PID" --vcpus 4 \
  --output guarded.json -- ssh GUEST \
  'cd AXON && python3 -B tools/rt_followup.py run --bench build/axon_rt_followup_bench --target vm --rt --cpus 1,2,3 --worker-cpu 0 --iterations 10000 --nonce {nonce} --output -'
python3 -B tools/rt_followup.py check guarded.json --strict --require-vm
```

게스트 표준 출력에는 JSON 하나만 허용한다. 시험 전·중·후 각 vCPU의 스레드 ID, 시작 시각, 단일 CPU 고정과 SMT 형제 중복을 확인한다. 표본 간격이 500ms를 넘거나 관측 기간이 짧으면 검증을 거부한다. 일회용 값과 해시로 게스트 기록을 연결한다. 호스트와 게스트의 신뢰, 표본 사이의 순간 이동, 다른 작업과의 코어 독점 여부는 별도로 확인해야 한다. 기존 스케일링 기록은 `tools/rt_scaling.py check --require-placement FILE`로 배치 근거가 빠진 사례를 걸러낸다.

## 마감 판정

기본 주기는 1,000µs, 대기 가드는 100µs다. GPU 결과는 기본적으로 선택 사항이다. `--required`를 지정하면 같은 요청의 CPU 정시 완료와 신선한 결과 소비가 모두 필요하다. 기본 경로에서는 다음 주기부터 수거하므로 `--freshness-us`의 기본값은 2,000µs다. 나이는 절대 예정 시각부터 실제 소비까지 잰다. 한도와 같은 시각도 지연이다.

| 계수 | 분해 |
| --- | --- |
| 예정 | `skipped + cpu_on_time + cpu_late` |
| 예정 | `skipped + busy + expired_submit + accepted` |
| 제출 수락 | `returned + pending` |
| 회수 | `fresh + worker_late + expired_dispatch + stale` |

`service_late`는 작업자 완료부터 늦은 경우로 `worker_late`에 포함된다. `max_queue_ns`, `max_service_ns`, `worker_consumption_age_ns`로 대기·실행·소비를 구분한다. 마지막 주기 경계에도 수거하지 못한 요청은 종료 후 검증을 마쳐도 `pending`으로 남는다. 세대와 입력을 확인하고 작업이 끝날 때까지 슬롯을 다시 쓰지 않는다.

엄격 판정은 필수 누락, 오래된 요청과의 불일치, 생산자의 경미·중대 페이지 폴트 및 C++ 할당 횟수가 모두 0이어야 한다. 할당 계측 범위는 해당 스레드에서 가로챈 C++ `new`다. C 할당 함수, 다른 스레드, 드라이버 내부 할당은 제외된다. 통과 범위는 관측한 장비와 부하 및 시간에 한정한다.

## 별도 CPU에서 부하 재현

리눅스의 CPU 0~3을 사용할 수 있는 경우의 예다. 주기 생산자와 일반 작업자 외에 부하 전용 CPU가 하나 필요하다. 시험 계정에 FIFO 실행과 메모리 잠금이 준비되어 있어야 `--rt`를 사용할 수 있다. 결과 경로는 매번 새로 지정한다.

```bash
for load in memory network; do
    python3 -B tools/rt_competing_load.py --cpu 3 --load "$load" --output "$load-load.json" -- \
        python3 -B tools/rt_followup.py run --bench build/axon_rt_followup_bench \
        --worker-cpu 0 --target vm --cpus 1,2 --iterations 10000 --required --rt \
        --load "$load" --output "$load.json"
    python3 -B tools/rt_followup.py check "$load.json" --require-joint
done
```

`memory`는 32MiB 버퍼 두 개 사이의 복사, `network`는 로컬 TCP 루프백에서 4KiB 메시지 전송과 수신을 반복한다. 외부 네트워크 장치의 대역폭은 측정하지 않는다. 부하 기록은 별도 프로세스의 전송량과 실행 구간을 포함한다. [게스트 실측표](../benchmarks/gpu-followup-20261227/guest.csv)의 초당 바이트는 해당 기록의 총 페이로드를 경과 시간으로 나눈 값이다.
