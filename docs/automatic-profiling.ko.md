# 처음 실행할 때 설정을 고르고 다시 사용할 때 검증하기

[CPU 보정 캐시](profile-cache.ko.md) · [추론 세션](inference-session.ko.md) · [실행 중 지연 감시](performance-guard.ko.md) · [DB 입력과 결과 확인](database-inference.ko.md)

일반 모델은 아래 예제처럼 `axon::prepare`를 한 번 호출한다. 장비와 AXIR을 확인하고 후보를 실행해 결과 전체와 지연을 비교한다. 이후 요청에서는 같은 실행 계획과 출력 버퍼를 재사용한다. 첫 실행에 긴 주기 시험이 필요하다면 [오프라인 검증](#주기가-있는-요청)을 별도로 수행한다.

## C++에서 시작하기

C++23과 `axon::inference`를 사용한다. [설치 예제](inference.md#run-a-synthetic-model)의 합성 모델을 사용한 실행 가능한 프로그램이다.

```cpp
#include <axon/inference_session.hpp>
#include <chrono>
#include <iostream>

int main() {
    using namespace std::chrono_literals;
    auto session = axon::prepare("demo.axir", {.latency = 1ms, .prepare_budget = 2s});
    std::vector<float> input(session.input().size(), 0.25f);
    auto output = session.make_output();
    session.run(input, output);
    std::cout << session.explain() << '\n';
}
```

실제 예시를 제공할 때는 `axon::prepare(path, input, options)`를 쓴다. 예시를 생략하면 AXIR 형상에 맞춰 결정적인 입력으로 보정한다. 매번 달라지는 첫 요청을 그대로 예시로 주면 키도 매번 바뀐다. 대표값을 고정하거나 `Session::prepare_family`에 서로 다른 고정 입력 두 개를 전달한다. 입력과 결과의 정확도 계약은 자동 보정 과정에서도 그대로 유지한다.

| 진입점 | 동작 |
|---|---|
| `axon::prepare` | 기본적으로 `Profiling::automatic`과 장치 자동 선택을 사용한다. CUDA는 별도 허용이 필요하다. |
| `Session::prepare`와 `axon_infer_session` | 기존 기본값은 `Profiling::standard`와 CPU다. `goal.profiling` 또는 `--profiling`으로 전환한다. |
| `RuntimeOptions::automatic()` | 기존 CPU 보정과 파일 캐시를 연결한다. 세부 커널 탐색은 `tune_kernels`로 선택한다. |
| `db::AutomaticProfiles` | 기존 배치 표본 또는 등록된 경로의 쌍별 검증 기록을 사용한다. 운영 DB에 벤치마크 쿼리를 생성하지 않는다. |

기본 디렉터리는 `$XDG_CACHE_HOME/axon` 또는 `$HOME/.cache/axon`이다. 자동 모드가 소유자 전용 디렉터리를 준비한다. 이미 생성한 0700 디렉터리를 `profiles`에 지정해 애플리케이션별로 분리할 수도 있다. 잘못된 권한은 거절한다. [키와 캐시 검증](inference-session.ko.md#프로파일과-계측)에 장비, 드라이버, 실행 파일, 부팅 식별자, 스케줄링, 모델과 입력, 부하, 후보 설정이 포함된다. 실제 외부 부하는 호출자가 `contention`에 반영한다. 사용자가 직접 수정한 파일을 인증하는 기능은 없다.

## 자동 보정의 범위

- `--profiling auto`에서 일반 모델은 처음에 전체 후보를 비교한다. 일반 힌트 `.inference`가 있으면 저장 후보와 기준 경로를 다시 측정한다. 두 구간에서 지속적인 악화가 감지되거나 목표를 놓치면 탐색을 확대한다. 명시적 새 측정은 `--profiling qualify`로 실행한다.
- 일반 지연 목표는 선택 기준이다. `session.explain()`의 JSON 필드 `target_met`이 거짓일 수 있다. 엄격한 접수가 필요하면 주기와 마감을 함께 설정한다.
- 자동 모드의 기본 준비 예산은 2초다. `--prepare-budget-ms` 또는 `prepare_budget`으로 지정한다. 파일 잠금 대기와 후보·측정 경계에서 확인하며 초과하면 준비를 거절한다. 이미 시작한 파일 접근, GPU 호출, 운영체제 스케줄링, 동기화와 정리는 선점하지 못한다. 전체 함수 반환 시간 상한이나 WCET가 아니다. 일반 보정이 오래 걸리면 별도 준비 시점에 예산을 늘리거나 `qualify`를 사용한다.
- C++에서 `PrepareOptions::cuda_idle`을 명시하거나 CLI에 `--device auto --cuda-idle`을 제공하면 허용된 유휴 GPU와 CPU를 검토한다. 기존 단일 UUID 검사, NVML 유휴 상태, 메모리 여유, 필수 분할 및 CUDA 참조 검증 제약을 유지한다. `--device auto`만으로 GPU를 사용하지 않는다. CPU 전용은 `Device::cpu` 또는 `--device cpu`를 사용한다. SM 분할이나 준비 성공이 다른 프로세스, 메모리 대역폭, DMA와 지연을 보장하지 않는다.

## 주기가 있는 요청

아래는 합성 모델로 실행하는 짧은 동작 시험이다. 같은 실행 파일, 같은 사용자와 장비, 같은 예시와 설정에서 두 명령을 실행한다. 설치 경로를 `sdk`에 지정한다. CLI에서 만든 기록은 다른 실행 파일인 C++ 앱의 승인에 사용할 수 없다. 같은 앱에서 준비용 진입점을 제공한다.

```bash
profiles=$(mktemp -d)
options=(demo.axir --device cpu --mode strict --period-us 10000
         --deadline-us 50000 --samples 4 --profiles "$profiles")
"$sdk/bin/axon_infer_session" "${options[@]}" --profiling qualify
"$sdk/bin/axon_infer_session" "${options[@]}" --profiling auto
```

C++에서는 `auto goal = axon::inference::Goal::strict_periodic({.period=10ms, .deadline=50ms});`로 시작한다. 준비 전용 실행에 `goal.profiling = axon::inference::Profiling::qualify;`를 설정하고, 실제 시작 시에는 `Profiling::automatic`으로 바꿔 `Session::prepare(path, goal)`을 호출한다. `PrepareOptions`에서도 같은 모드를 선택할 수 있다. 두 단계에서 보정 입력, CPU 우선순위, 동시성, 버스트, 반복 수, 부하와 자원 제한을 동일하게 유지한다.

| 모드 | 재생 범위와 실패 동작 |
|---|---|
| `standard` | 기존 방식대로 고정 도착을 전부 재생한다. 일반 힌트는 자동 접수의 근거로 사용할 수 없다. |
| `qualify` | 전체 후보 탐색, 별도 반복 검증, 선택 경로 최종 확인까지 거쳐 `.qualified`를 기록한다. 같은 키로 동시에 검증하려는 두 번째 작성자를 거절한다. 검증을 새로 시작할 때 이전 기록을 폐기하므로 실패 또는 중단 시 다음 자동 시작은 거절된다. |
| `auto` | 유효 기록과 장비 조건을 검사한 뒤 해당 경로에서 입력 2개를 실제로 실행한다. 입력당 예열은 최대 2회, 측정은 최대 8회다. 결과와 지연을 확인하고 준비가 끝날 때 기록을 다시 읽는다. 재생 시간표를 기다리지 않으며 기존 검증 기록의 수명을 연장하지 않는다. |

고정 도착의 `qualify`와 `auto`에는 주기와 마감을 함께 지정한다. `strict`도 두 항목이 모두 필요하다. 동시 접수와 주기 제한은 `strict`로 선택한다. 자동 시작 시 기록이 없거나 만료·손상됐거나 확인에 실패하면 `NotQualified`와 이유를 반환한다. CLI는 이때 종료 코드 2이며 결과 파일을 만들지 않는다. 입력 오류 또는 준비 예산 초과는 종료 코드 1이다. 승인 후 유효기간이 끝나면 새 접수를 거절하며 기존 티켓은 회수할 수 있다. 기본 TTL은 3,600초다. 실행 중인 세션은 파일을 매번 조회하지 않으므로 애플리케이션이 경합 조건 변경이나 재검증 시점에 직접 중단하고 새 세션으로 교체한다.

`evidence=cached_qualification`의 `qualification_windows`와 `qualification_arrivals`는 이전 독립 검증과 최종 확인의 합이다. `validation`과 후보 `rounds`는 현재 시작 시 실행한 짧은 확인이다. 원래 주기, 독립 버스트와 배경 부하를 다시 검증했다는 뜻으로 해석하지 않는다. 시작 확인에서는 배경 요청을 생성하지 않는다. 표본 4개는 기능 시험 전용이다. 모델 경로 검증과 [DB 전체 경로의 별도 채택 조건](database-inference.ko.md)은 구분한다.

검증 시간표 한 구간은 `ceil(samples / burst) × period`다. 성공 후보 두 개, 탐색 2회, 검증 2회, 최종 확인 1회면 9개 구간이다. 1분 주기, 128개 표본, 버스트 1개에서는 시간표만 19시간 12분이다. 자동 모드는 긴 검증을 운영 시작으로 미루거나 짧은 주기의 합격으로 대체하지 않는다. 검증을 수행할 유휴 시간을 따로 확보해야 한다.

[재시작 비용 측정](../benchmarks/inference/automatic.md)에서 설치한 CLI로 측정한 전체 재생 시간과 자동 시작 시간, 준비 후 요청 비용, RSS와 모든 표본을 확인할 수 있다.

## 실행 중 부하 변화

`session.performance()` 또는 `pipeline.performance()`가 고정 크기 구간의 지연과 실패, 배경 허용량, 재측정 요청을 제공한다. 선택 작업을 제출할 때만 `try_background_credit()`을 사용한다. [변경 규칙](performance-guard.ko.md)에 따라 허용량을 조정한다. 필수 작업과 마감에 영향을 주는 백그라운드 처리량은 애플리케이션이 별도로 보장한다.

일반 CPU 자동 세션은 모든 요청과 배경 호출을 끝낸 뒤 `session.refresh_if_needed(path, goal, example)`로 지속적인 악화에 대응할 수 있다. 예시를 생략해 준비했다면 이 호출에서도 생략한다. 재측정 요청이 없으면 거짓을 반환한다. 새 엔진 준비에 실패하면 예외를 전달하고 원래 엔진을 유지한다. 교체 중에는 두 엔진의 메모리가 필요하다. 성공 시 세션 계측은 초기화되고 이전에 빌린 키와 경로 문자열은 무효가 된다. 통계가 필요하면 먼저 내보낸다. GPU, 고정 도착, 외부 경로 지정, 두 입력을 직접 지정한 경우와 DB 세션은 별도 검증과 재준비를 사용한다. 실행 중 자동 컴파일이나 백그라운드 실험을 시작하지 않는다.
