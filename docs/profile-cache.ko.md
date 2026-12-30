# 자동 보정 캐시 사용하기

C++ CPU 런타임의 보정값을 재실행 때도 쓰려면 `RuntimeOptions::automatic()`으로 시작한다. `axon::runtime`에 링크한 앱에서 초기화할 때 한 번만 호출한다.

```cpp
#include <axon/runtime.hpp>
#include <iostream>

int main() {
    auto options = axon::RuntimeOptions::automatic();
    options.max_threads = 1;
    auto runtime = axon::Runtime::start(options);
    const auto& plan = runtime.plan();
    std::cout << options.cache_directory << '\n';
    if (plan.cache == axon::CacheStatus::hit)
        std::cout << "Reused CPU calibration\n";
}
```

일반 `RuntimeOptions{}`도 기본적으로 자동 보정한다. 파일 저장은 꺼져 있다. `automatic()`은 기존 설정에 사용자 전용 캐시 경로만 채운다. 임의의 경로가 필요하면 기본 옵션의 `cache_directory`에 이미 확보한 전용 디렉터리를 직접 지정한다.

## 캐시 위치

다른 모듈에서도 [`axon::profile_directory()`](../include/axon/profile_directory.hpp)를 호출하면 같은 디렉터리를 쓸 수 있다. 경로 결정과 파일 접근은 요청을 받기 전에 끝낸다.

- 절대 경로인 `XDG_CACHE_HOME`이 있으면 그 아래 `axon` 디렉터리를 사용한다. 비어 있거나 상대 경로이면 `$HOME/.cache/axon`을 사용한다. 이때 HOME은 존재하는 절대 경로여야 한다.
- 캐시 디렉터리가 없으면 생성한다. 마지막 `axon`은 현재 사용자 소유의 0700 디렉터리여야 한다. 기존 파일과 디렉터리의 권한을 바꾸지 않는다.
- 경로 중간의 심볼릭 링크, `..`, 다른 사용자가 바꿀 수 있는 상위 경로, 소유자 또는 권한 불일치가 있으면 예외를 던진다. 실사용자와 유효 사용자의 UID 또는 GID가 달라도 거부한다. 실패 시 공유 임시 경로에 저장하지 않는다.

## 최초 실행과 재실행

[CPU 런타임](../src/runtime.cpp)은 캐시 키가 일치하면 기존 표본으로 구현을 다시 선택한다. 장비, 빌드, 작업 형상, 스레드 제한 등 [키에 포함된 조건](../src/profile_cache.cpp)이 바뀌면 다른 기록을 찾는다. `plan.cache`에서 CPU 런타임의 결과를 확인한다.

| 상태 | 의미 |
|---|---|
| `written` | 이번 준비에서 얻은 표본을 저장했다. |
| `hit` | 저장된 표본을 재사용했다. |
| `unavailable` | 캐시를 사용할 수 없었거나 이번 보정이 완료되지 않았다. |
| `disabled` | 이 런타임의 보정 캐시를 사용하지 않았다. |

`options.cache_only = true`이면 캐시에 없는 CPU 실행 경로의 보정 시험을 건너뛴다. `options.retune = true`이면 재보정한다. 두 설정은 함께 사용할 수 없다. 수치 커널 탐색은 `tune_kernels`로 별도 선택한다.

CPU 표본을 재사용해도 모델이나 DB의 지연 조건 충족 여부는 따로 확인한다. [추론 세션](inference-session.ko.md)과 [DB 경로 검증](database-inference.ko.md)은 독립적인 키와 판정 기준을 쓴다.
