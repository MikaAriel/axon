# GPU 프로파일 자동 적용과 이전 버전 복원

[프로파일 사용법과 빌드](gpu-policy.ko.md) · [수집 및 설치 도구](../tools/authorize_gpu_policy.py) · [실행 시 검증 코드](../python/_axon_gpu.py)

`axon.Runtime()`은 GPU별 설치 파일을 첫 장치 상주 계획에서 읽는다. 사용자 배열과 계획은 캐시하지 않는다. 어떤 파일도 설치하지 않으면 기존 기본 경로를 사용한다.

| 목적 | 파일 | 적용 범위 |
|---|---|---|
| 한 번의 부팅에서 실험 | `collect`의 `execution.json` | 해당 장치와 부팅에서 `Runtime(gpu_profile=...)`로 직접 지정 |
| 이전 측정 재현 | `benchmark_gpu_policy.py`가 만든 원본 또는 경량 파일 | 직접 지정 및 오프라인 재검증 |
| 자동 적용 | `install`의 `<device_key>.json` | 검증 기록을 포함한 파일. 환경 변수와 자동 검색에 사용 |

로컬 실행표에는 독립 감사에서 탈락한 후보도 남는다. 진단용 파일을 설치 폴더에 복사해도 활성화되지 않는다. 해시는 자료의 일관성을 검사한다. 서명이나 배포자 신원은 확인하지 않으므로 생성·검토·배포 경로 모두 신뢰하는 계정만 수정할 수 있도록 관리한다.

## 1. 부팅마다 한 번 수집

Linux에서 CUDA·Python·CUDA 연산을 켠 빌드를 준비한다. 아래 명령은 저장소 루트 기준이다. 재부팅 후에도 유지되는 경로에 결과를 보관한다. 장치, CPU 허용 목록, BLAS 스레드 설정, AXON 빌드, 드라이버, 라이브러리와 도구 소스를 모든 수집과 최종 검증에서 동일하게 유지한다. `CUDA_VISIBLE_DEVICES`로 GPU 하나를 노출하면 프로세스 안의 장치 번호는 0이다.

```bash
export PYTHONPATH="$PWD/build"
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tool=tools/authorize_gpu_policy.py
store="$HOME/.local/share/axon/gpu/observations"
python3 -B "$tool" collect "$store/boot1"
python3 -B "$tool" verify "$store/boot1"
```

다음 두 부팅에서 각각 새 경로 `boot2`, `boot3`로 수집한다. 도구는 서버를 재부팅하지 않는다. 프로세스 재시작은 독립 부팅으로 세지 않는다. 모든 단계에서 GPU를 사용하고 실시간 작업과 분리해 실행한다. `verify`만 수행할 때 GPU는 필요하지 않다.

특정 조건만 시험하려면 모든 부팅에서 같은 조건을 선택한다. 예를 들어 FP32 1,024² 전치는 다음과 같다.

```bash
python3 -B "$tool" collect "$store/check-transpose" --op transpose --bits 32 --side 1024
```

`collect`는 입력 시드와 형상 목록을 `manifest.json`에 먼저 고정한다. 선별, 확인, 실행표 재생, 감사가 별도 프로세스에서 진행된다. 선별은 두 시드를 사용하며 튜닝·확인·재생·감사 입력과 겹치지 않는다. 단계별 기록 `*.receipt`는 환경과 이전 단계 지문, 산출물 해시를 보존한다. 부팅과 빌드, 실행 조건이 달라지면 중단한다. 이미 있는 출력 디렉터리는 덮어쓰지 않는다.

- `screen.gz`, `confirm.gz`, `audit.gz`의 개별 시간과 순서로 총시간, p50, p99와 1ms 초과 횟수를 재구성한다.
- 선별과 확인에 통과한 등록 조건은 `execution.json`에서 확인할 수 있다. `replay.json`은 1,000회 조건과 미등록 999회 조건에 각각 예상한 실행 경로가 선택됐는지 기록한다. 계획을 실행하여 출력도 확인한다.
- `verified.json`의 `selected`는 확인 통과 수, `passed`는 독립 감사까지 통과한 수다. 선별 통과가 없으면 이후 측정을 생략하고 0개로 기록한다. 수집 명령의 정상 종료만으로 배포 가능하다고 판단하지 않는다.

## 2. 공통 조건과 최종 실행표 검증

```bash
python3 -B "$tool" review "$store/review1" "$store/boot1" "$store/boot2" "$store/boot3"
python3 -B "$tool" verify "$store/review1"
```

`review`는 부팅 자료를 결과 폴더에 복사하고 원자료와 도구 해시를 재검증한다. 3~64개 서로 다른 부팅에서 형상·호출 수·커널·알고리즘 설정이 모두 일치하고 각 감사에서 통과한 조건의 교집합을 사용한다. 공통 후보가 없으면 중단한다. 공통표를 고정하고 실제 GPU에서 아직 쓰지 않은 입력으로 재생과 감사를 수행한다. 이 최종 검증은 별도 프로세스에서 수행하며 부팅 횟수를 추가하지 않는다.

최종 `selected`가 양수이고 `passed`와 같아야 설치할 수 있다. 한 조건이라도 탈락하면 이전 설치를 유지한다. 실패한 조건을 제거해 실행표가 바뀌면 새로운 검증 자료가 필요하다. 원자료나 도구가 변경되었을 때는 기존 검토 결과를 덮어쓰지 않는다.

## 3. 설치와 복원

```bash
export AXON_GPU_PROFILE_DIR="$HOME/.local/share/axon/gpu/installed"
python3 -B "$tool" install "$store/review1" --directory "$AXON_GPU_PROFILE_DIR"
```

설치는 부팅별 원자료, 재생 및 감사 결과와 최종 실행표를 다시 대조한 뒤 파일 한 개에 실행표와 검증 기록을 묶는다. 장치별 잠금 아래 같은 파일 시스템에서 원자적으로 교체한다. 기존 파일이 있으면 기본적으로 중단한다. 검증된 새 버전으로 바꾸려면 `--replace`를 명시한다.

```bash
python3 -B "$tool" install "$store/review2" --directory "$AXON_GPU_PROFILE_DIR" --replace
python3 -B "$tool" rollback "$device_key" "$previous" --directory "$AXON_GPU_PROFILE_DIR"
```

`device_key`는 설치 결과 `installed`의 확장자를 뺀 장치 키다. `previous`는 교체 직전 버전의 지문이며 설치본은 `history/<device_key>/<version>.json`에 남는다. 복원은 보관한 설치본의 지문과 장치 키를 대조해 진행한다. 새 프로세스 또는 `rt.clear_cache()` 후 다음 계획부터 적용된다. 이미 바인딩된 계획은 유지된다. 파일을 무시하려면 `axon.Runtime(profile="off")`를 사용한다.

## 범위

- `AXON_GPU_PROFILE`과 `AXON_GPU_PROFILE_DIR` 모두 검증 기록이 있는 설치본을 요구한다. 실행 시 장치·빌드·라이브러리·CPU 허용 목록·Python 및 NumPy 버전·스레드 설정이 다르면 기본 경로를 선택한다. `rt.gpu_profile_status`와 `rt.last_selection`으로 확인한다.
- 이 절차는 행렬곱, 행렬·벡터 곱, 전치와 마스크 가중합의 기존 장치 상주 규칙을 다룬다. 호스트 배치의 복사 방식·소유권·예산·슬롯·출력 공개 시점을 나타내는 `batch_key`는 별도 진단용이다. 배치 기록을 상주 규칙으로 승격하지 않는다.
- 실시간 마감 보증, 긴 부하에서의 지연 분포와 다른 GPU에 대한 적용은 별도로 검증한다.
