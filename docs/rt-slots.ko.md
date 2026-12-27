# 주기 실행, 고정 슬롯 작업자와 CPU 격리 진단

## 한 스레드에서 주기 실행

짧은 계산을 끝낼 때까지 호출자가 기다린다면 같은 스레드에서 준비된 계획을 실행할 수 있다. [PeriodicTimer](../include/axon/task/periodic.hpp)는 Linux의 단조 시계로 최초 예정 시각에서 매 주기를 계산한다. 대기에 동적 메모리 할당이 없으며 스케줄러, CPU 배치, 메모리 잠금은 호출자가 설정한다.

```cpp
#include <axon/task.hpp>
#include <chrono>
#include <cstdint>
#include <system_error>

// execute는 미리 준비해 둔 작업을 실행하고 성공 여부를 반환한다.
std::uint64_t measure(auto execute, std::uint64_t periods) {
    using namespace std::chrono_literals;
    using Clock = axon::clock;
    axon::task::PeriodicTimer timer(Clock::now() + 2ms, 1ms);
    std::uint64_t missed = 0;
    while (periods) {
        auto tick = timer.wait();
        if (!tick) throw std::system_error(tick.error(), std::generic_category());
        if (tick->skipped >= periods) return missed + periods;
        missed += tick->skipped;
        periods -= tick->skipped + 1;
        if (Clock::now() >= tick->deadline || !execute() || Clock::now() >= tick->deadline)
            ++missed;
    }
    return missed;
}
```

여러 주기가 지났으면 가장 최근 주기만 돌려준다. `skipped`는 그 전에 놓친 주기 수다. 예를 들어 최초 예정 시각보다 2.4ms 늦게 깨면 2건을 건너뛰고 다음 마감까지 0.6ms가 남는다. 늦게 끝난 작업도 원래 시간표를 바꾸지 않는다. 누락된 입력을 모두 처리해야 하는 시스템은 별도의 대기열과 초과 처리 정책을 둔다.

세 번째 인수 `spin_guard`는 0 이상, 한 주기 미만이다. 기본값 0에서는 예정 시각까지 절대시각 대기만 한다. 예를 들어 100µs를 주면 100µs 일찍 대기에서 복귀하도록 요청하고 예정 시각까지 CPU를 사용한다. `resumed`는 수면 복귀 또는 이미 대기 구간을 지난 진입 시각이고 `woke`는 최종 대기 종료 시각이다. 전력과 CPU 여유를 확인하고 [같은 부하에서 측정](../benchmarks/periodic-rt.ko.md)한 뒤 설정한다. 타이머는 실행 중인 연산을 중단하지 않는다.

## 다음 주기 전에 결과 회수

작업자의 결과가 다음 예정 시각보다 일찍 필요하면 이미 정해진 여유 구간에서 `wait_checkpoint`를 한 번 사용할 수 있다. 아래 코드는 `timer.wait()`로 유효한 `tick`을 얻고 CPU 계산과 제출을 마친 뒤 실행한다. 주기는 1ms, 가드는 100µs로 가정한다.

```cpp
auto window = timer.wait_checkpoint(*tick, 300us);
if (!window) throw std::system_error(window.error(), std::generic_category());
if (*window) {
    // 사전에 정한 슬롯 수까지만 확인한다.
    for (unsigned i = 0; i < slot_count; ++i) {
        auto result = worker.try_take();
        if (!result) {
            if (result.error() != axon::status::busy) handle_queue_error(result.error());
            break;
        }
        consume(*result);
    }
}
```

시각은 `tick->scheduled + 300us`로 고정한다. 도착 전에 제출을 마치면 그 시각까지 절대시각 수면에 들어간다. 이미 지났지만 다음 가드 전이면 바로 참을 반환한다. 가드에 진입했으면 거짓을 반환하며 이후 `timer.wait()`가 원래 일정과 건너뛴 주기 수를 유지한다. 오류는 양의 errno다. 오프셋은 0보다 크고 `주기 − 가드`보다 작아야 하며, 직전 릴리스만 유효하다.

결과가 아직 준비되지 않았으면 다음 주기 시작 시 회수를 재시도한다. 회수 시간만큼의 여유를 확보하고 세대, 결과 신선도, 실패 원인을 확인해야 한다. 이미 시작한 연산은 슬롯 수명 동안 계속된다. [중간 회수 시험](rt-followup.ko.md#주기-중간에-회수하는-선택-기능)에는 추가 기상 비용과 CPU 마감도 기록한다.

## 늦은 계산에 예비 스레드 사용

같은 입력으로 몇 번 계산해도 부작용이 없는 연산에는 [`FirstResult<T>`](../include/axon/task/first_result.hpp)를 사용할 수 있다. 이 객체는 완성된 결과 중 하나의 주소만 게시한다. 스레드를 생성하거나 계산을 취소하지 않는다. 외부 장치 쓰기, 주문, 전송 같은 부작용은 결과를 읽는 한 곳에서만 처리한다.

```cpp
#include <axon/task.hpp>
#include <array>

using Vector = std::array<float, 256>;
struct Release {
    Vector primary{}, backup{};
    axon::task::FirstResult<Vector> result;
};

// 두 스레드가 같은 주기의 입력을 읽고 각자 자신의 출력 공간에 쓴다.
void attempt(Release& job, bool backup, auto compute) {
    if (job.result.get()) return;
    auto& out = backup ? job.backup : job.primary;
    if (compute(out)) (void)job.result.try_publish(out);
}
```

- 두 스레드가 같은 주기 번호와 최초 예정 시각을 공유한다. 예비 스레드는 예를 들어 250µs 뒤 스스로 깨어난다. 주 스레드가 늦더라도 예비 실행을 깨울 필요가 없다. 두 실행의 마감은 모두 원래 예정 시각 + 1ms다.
- `get()`은 게시 전에는 `nullptr`, 이후에는 승자의 `const T*`를 돌려준다. 확인과 계산 사이에도 다른 스레드가 게시할 수 있다. `try_publish()`가 참을 돌려준 쪽만 게시에 성공했다. 출력 벡터는 복사하지 않는다.
- 주소가 바뀌지 않는 별도 출력 버퍼를 준비한다. 임시 객체를 넘길 수 없다. 공개한 값은 읽는 동안 수정하지 않는다. 소유자는 두 계산과 모든 읽기가 끝난 뒤에만 결과 객체와 버퍼를 재사용한다. 결과를 먼저 읽었어도 늦은 계산은 진행 중일 수 있다.
- [시험 예제](../tests/periodic_recovery_bench.cpp)는 두 작업자의 완료 위치와 수집기의 반환 위치를 비교해 슬롯을 순환 재사용한다. 건너뛴 주기도 완료 위치에 반영한다. 공간이 부족하면 미회수 슬롯을 덮어쓰지 않고 `exhausted`를 기록한다. 이 예제의 수집기는 검증용이며 실제 제어 출력을 담당하지 않는다.

기본 실행은 단일 스레드다. 전력과 여유 코어가 제한되는 보드에서는 [비교 측정과 적용 한계](../benchmarks/periodic-recovery.ko.md)를 먼저 확인한다.

## 고정 슬롯을 통한 작업 위임

[SlotWorker](../include/axon/task/slot_worker.hpp)는 한 생산자가 한 작업자에게 짧은 요청을 넘기고, 같은 생산자가 순서대로 완료를 회수한다. 1회 제출마다 프레임이나 요청 풀을 대여할 필요가 없다. 인터페이스는 C++23이고 `axon::runtime`에 연결한다. Local, Bulk, CUDA는 선택 사항이다.

## 사용 예

```cpp
#include <axon/task/slot_worker.hpp>
#include <chrono>
#include <cstdint>

int main() {
    using namespace axon;
    using namespace std::chrono_literals;
    auto budget = std::make_shared<memory::MemoryBudget>(1 << 20);
    task::SlotOptions cfg{.slots = 4, .budget = budget};
    task::SlotWorker<unsigned, unsigned> worker(cfg,
        [](context, unsigned value, task::SlotTicket) { return value + 1; });

    auto job = worker.try_submit(context::for_timeout(1s), 41);
    if (!job) return 1;
    // 이 예제는 일반 스레드에서 완료를 기다린다.
    for (;;) {
        auto done = worker.try_take();
        if (done) return done->ticket == *job && done->outcome == 42 ? 0 : 2;
        if (done.error() != status::busy) return 3;
        std::this_thread::yield();
    }
}
```

실시간 생산자는 제어 주기마다 정해진 횟수만 `try_take()`를 호출하고 응답이 늦으면 애플리케이션의 기한 초과 정책을 따른다. 작업자보다 높은 우선순위로 같은 코어에서 결과를 기다리는 루프는 작업자 실행을 막을 수 있다.

## 소유권과 완료

- 생성 스레드가 제출·취소·회수·종료를 담당한다. 입력과 출력은 자명하게 복사할 수 있는 작은 값이다. 대량 데이터는 미리 확보한 외부 블록의 인덱스로 전달하고, 원본을 포함한 소유권은 애플리케이션이 유지한다.
- 제출과 완료는 순서가 같아 두 방향의 SPSC 전달에 같은 물리 슬롯을 쓴다. 생산자가 빈 슬롯에 요청을 게시하고 작업자가 처리 후 완료를 게시한다. 생산자가 결과를 복사해 가져가야 해당 슬롯을 다시 쓸 수 있다. 모든 슬롯이 점유되면 `busy/not_sent`로 거절한다.
- 티켓에 작업자 ID, 슬롯 인덱스와 세대가 들어 있다. 다른 작업자나 이전 세대의 티켓으로 취소할 수 없다. `cancel(ticket)`이 성공한 요청도 완료를 회수해야 한다. 작업 시작 전의 취소나 만료는 콜백을 생략하고 완료에 `cancelled/not_sent` 또는 `expired/not_sent`를 기록한다.
- 실행 중 취소가 늦으면 `busy/uncertain`을 돌려준다. `context.stop`으로 협력적 취소를 구현할 수 있다. 실행 중 기한이 지나면 실제 결과를 보존하고 `late`를 기록한다. 호출자는 회수 시점의 기한도 따로 확인한다. 예외는 `internal/uncertain`으로 변환한다.
- 작업자가 콜백 반환 직후 완료를 게시한다. GPU 작업을 맡길 때는 일반 우선순위의 별도 작업자가 장치의 마지막 접근까지 확인한 후 반환해야 한다. CUDA 제출 함수만 호출하고 즉시 반환하면 외부 저장소를 안전하게 재사용할 수 없다. 오류로 완료를 보장할 수 없는 외부 블록은 어댑터가 격리한다. 이 작업자 자체는 CUDA 이벤트를 조회하지 않는다.
- `close()`는 새 제출을 막고 수락된 요청 처리를 계속한다. 이후 `try_take()`가 `closed`를 반환하면 완료 회수가 끝난 상태다. 소멸자는 작업자 종료를 기다리고 미회수 결과를 폐기하므로 기한 밖에서 호출한다. 콜백에서 작업자를 파괴하거나 생산자가 접근하는 중에 파괴하지 않는다.

## 메모리와 스케줄러

슬롯 제어 정보와 값 저장소는 초기화 시 두 곳에 독립 매핑하고 페이지 단위로 예산을 잡는다. 전체 페이지를 미리 접근하고 `reserved_bytes()`에 두 매핑의 합을 제공한다. 사용자 데이터, 작업자 객체와 스택, 스레드와 외부 라이브러리 내부 비용은 별도다. `Runtime`과 같이 사용할 때는 `cfg.budget = rt.managed_budget()`로 같은 예산을 전달할 수 있다.

`cfg.realtime`의 `lock_queue`는 제어 정보, `lock_pools`는 입출력 값 저장소에 Linux `mlock`을 적용한다. CUDA 호스트 메모리 등록은 별도다. 슬롯 작업자는 항상 SPSC로 처리하며 스택 사전 접근·잠금, RT 커널 필수 조건, 스케줄러와 우선순위에는 [기존 실행 정책](execution.ko.md)을 적용한다. 필수 조건 실패 시 시작하지 않는다.

준비 후 생산자의 정상 제출·완료 경로는 C++ 동적 할당과 일반 풀 뮤텍스를 쓰지 않는다. 요청 알림에는 POSIX 세마포어를 사용하므로 커널 깨우기와 스케줄링 비용이 남는다. 콜백, 호출자 입력 준비, 사용자 중단 토큰 생성, 외부 블록 할당은 별도다. 하드 실시간 보장은 실물에서 별도로 검증한다.

## 읽기 전용 CPU 진단

```sh
axon_rt_profile
axon_rt_profile --rt-cpu 2 --helper-cpu 4 --pci-device 0000:41:00.0
axon_rt_profile --rt-cpu 2 --helper-cpu 3 --net-device data0
```

인수가 없으면 첫 허용 CPU를 조회한다. 예시 ID는 실제 환경에 맞춘다. [진단 코드](../src/isolation.cpp)는 CPU 마스크, 스케줄러, IRQ 또는 시스템 한도를 변경하지 않는다.

- `allowed`는 현재 스레드의 유효 마스크에 포함되는지 나타낸다. `share_core`는 커널의 SMT 형제 목록으로 확인한다. 가상 환경의 토폴로지가 호스트 물리 구조와 다를 수 있다.
- `isolated`와 `nohz_full`은 sysfs에 표시된 CPU 목록이다. `effective_irqs`는 읽을 수 있는 IRQ의 유효 대상과 겹치는 번호다. 발생 횟수와 실제 처리 시간을 측정하지 않는다. `irq_readable`, `irq_visible`, `irq_enumerated`로 누락 가능성을 확인한다.
- `device_numa`는 지정한 PCI 장치의 노드다. 전송용 메모리와 보조 작업자의 노드 선택에 활용한다. AXON은 이 값으로 페이지를 자동 이동하지 않는다.
- `l3_cat_way_mask`, `l3_cat_min_bits`, `mba_min_bandwidth`, `mba_bandwidth_granularity`는 이미 마운트된 Linux resctrl에서 읽은 캐시 및 대역폭 제어 정보다. 읽을 수 없으면 `null`이다. AXON은 마운트하거나 시스템 할당 정책을 바꾸지 않는다.
- `cap_sys_nice`, `cap_ipc_lock`, 소프트 한도 `rtprio`, `rttime_us`, `memlock_bytes`, 현재 `locked_bytes`와 커널의 `sched_rt_period_us`, `sched_rt_runtime_us`는 준비 조건을 점검하기 위한 값이다. 실제 성공 여부는 작업자 초기화에서 확인한다. 조회할 수 없는 값은 JSON `null`, 무제한 소프트 한도는 `"unlimited"`로 표시한다.
- `worker_cpu`는 생성 스레드의 허용 마스크 안에서 고른다. GPU 보조 작업자를 만든 후 생산자 코어를 좁혀야 서로 다른 코어를 사용할 수 있다. 이 옵션은 다른 작업자와의 CPU 충돌을 자동 예약하지 않는다. 앱이 런타임별 CPU 배치를 조정해야 한다.

## KVM 시험의 물리 코어 중복 검사

게스트에서 서로 다른 CPU 번호를 선택해도 호스트에서 같은 물리 코어를 쓸 수 있다. [VM 213 시험](../benchmarks/host-isolation.ko.md#통신용-vcpu의-실제-배치)에서는 통신용 vCPU 0·1에 호스트 CPU 14와 63을 함께 허용했더니 123개 표본에서 모두 마지막 실행 CPU가 14였다.

고정 배치가 필요한 시험에서는 **VM을 실행 중인 Linux 호스트**에서 [rt_vm.py](../tools/rt_vm.py)를 사용한다. 같은 디렉터리의 `rt_network.py`에서 CPU 목록 파서를 가져온다. Proxmox의 VM ID 또는 QEMU의 프로세스 ID를 지정한다. 아래 `axon-rt-lab`은 같은 VM으로 연결되는 SSH 별칭의 예다.

```bash
# 현재 배치만 읽는다.
python3 tools/rt_vm.py --vmid 213 --vcpus 4

# 사전 검사에 통과하면 게스트에서 시험을 실행한다.
python3 tools/rt_vm.py --vmid 213 --vcpus 4 -- \
  ssh axon-rt-lab 'cd axon && build/axon_periodic_recovery_bench --cpu 2 --collector-cpu 0 --backup-cpu 3 --backup-us 50 --guard-us 100 --iterations 30000 --strict'
```

- `--vcpus`에는 통신·수집용을 포함한 **전체 개수**를 지정한다. 각 `CPU N/KVM` 스레드의 `Cpus_allowed_list`가 하나의 논리 CPU로 고정돼야 한다. 두 vCPU가 같은 논리 CPU를 쓰거나 `thread_siblings_list`가 겹쳐도 거부한다. 마지막 CPU 번호는 잠든 스레드에서 오래된 값일 수 있어 진단용으로만 기록한다.
- 명령 실행 전, 실행 중 약 100ms마다, 종료 직후에 배치와 스레드의 신원을 확인한다. 시작 전에 실패하면 명령을 실행하지 않는다. 실행 중 문제가 생기면 최초 실패를 보존하고 시험 명령이 정리 작업까지 마치도록 기다린다. 실행 결과는 **도구 종료 코드가 0일 때만** 유효하다.
- 단독 조회는 JSON을 표준 출력에 기록한다. 명령을 감싸면 명령의 출력을 그대로 전달하고 판정 JSON을 표준 오류에 남긴다. 배치 거부는 `rejected`와 코드 1, 정보 부족은 `unverified`와 코드 2다. 실행한 명령 자체가 실패하면 그 종료 코드를 돌려준다. `--strict`는 게스트의 기한 누락과 슬롯 부족도 검사한다.
- 이 검사는 선택한 VM 안의 vCPU끼리 물리 코어가 겹치는지 확인한다. 다른 VM, IRQ, QEMU의 보조 스레드, 표본 사이에 시작하고 끝난 변경까지 배제하지는 않는다. 호스트의 어피니티는 변경하지 않는다. 자유 배치와 고정 배치를 비교하는 시험에는 고정 배치 쪽에만 적용한다.

`ctest --test-dir build -R '^rt_vm$' --output-on-failure`로 판정 규칙을 시험할 수 있다. 이 단위 시험은 임시 파일을 사용한다. 실제 VM 배치 확인에는 위의 호스트 명령이 필요하다.

## VirtIO 시험망의 IRQ 분리

`network_irqs`는 지정한 장치의 MSI/MSI-X 벡터다. `network_irq_overlap`은 두 선택 CPU와 겹치면 `true`, 모두 확인해 겹치지 않으면 `false`, 정보가 부족하면 `null`이다. `housekeeping_cpus`는 두 CPU와 확인된 SMT 형제를 제외한 후보 목록이다. `sibling_topology_complete`가 거짓이면 물리 코어 분리 여부를 별도로 확인한다.

다음 예시는 4 vCPU 시험 VM에서 RT 작업에 2·3번, 통신에 0·1번을 쓰는 경우다. 먼저 적용 계획을 검토한다. 두 번째 명령만 커널 설정을 변경한다.

```bash
python3 tools/rt_network.py --interface data0 --cpus 0,1
sudo python3 tools/rt_network.py --interface data0 --cpus 0,1 --seconds 60
```

전용 VirtIO RX/TX 인터럽트만 큐 번호에 따라 배분한다. 기존 XPS·RPS 마스크에서 제외한 CPU를 빼고 비활성 기능은 켜지 않는다. 일부 가상 장치는 다음 인터럽트가 발생하면서 배치를 바꾼다. 별도 터미널에서 각 큐에 시험 트래픽을 흘리고 `active_seconds`가 출력된 뒤 측정한다. 서버도 `taskset -c 0,1`로 시작한다. 다른 장치의 IRQ나 호스트 vCPU 스레드의 배치는 바뀌지 않는다.

도구는 적용값을 확인한 뒤 지정 시간이 지나거나 오류가 발생하면 원래 설정 복구를 시도한다. 다른 IRQ 관리 도구와 동시에 사용하지 않는다. 강제 종료나 장치 교체 시에는 자동 복원이 보장되지 않는다. 종료 후 프로파일과 실제 IRQ 카운터를 다시 점검한다.

## 검증

```sh
cmake --build build --target axon_slot_worker_test axon_slot_worker_bench axon_rt_profile
ctest --test-dir build -R '^slot_worker$' --output-on-failure
build/axon_slot_worker_bench
```

벤치는 일반 스케줄러에서 8바이트를 넘기고 그대로 돌려받는다. 첫 두 허용 CPU로 생산자와 작업자를 각각 고정한다. CPU가 하나면 같은 CPU를 쓴다. 예열 100회 후 한 번에 요청 한 개로 5,000회 수행한다. `wall_ns`는 제출부터 생산자가 완료를 확인할 때까지, `queue_ns`는 작업 시작 전, `service_ns`는 작업자 처리 구간이다. `expired`는 시작 전 만료, `wall_deadline_misses`는 종료 관측까지 10ms를 넘긴 요청 수다.
