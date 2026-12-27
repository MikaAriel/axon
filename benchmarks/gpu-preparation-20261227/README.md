# V100에서 실행 정책을 읽고 전치 계획을 만드는 비용

[개발안](../../docs/gpu-optimization-plan.ko.md) · [요약 CSV](summary.csv) · [측정 코드](probe.py) · [사용한 정책](../gpu-policy-20261227/v100/policy.json)

2026-12-27. Tesla V100 SXM2 16GB 한 장, Xeon E5-2696 v4 호스트의 논리 CPU 11 고정, CPython 3.12.3, CUDA 12.6 빌드. 프로파일의 장치·빌드·부팅 일치와 실제 전치 커널 선택을 확인했다. 소스는 2차 최적화가 포함된 작업 트리다. 각 원자료에 저장된 지문을 통해 사용한 정책의 빌드 식별값을 확인할 수 있다.

## 방법

- FP32 1,024² 장치 입력과 출력을 미리 할당했다. 같은 부팅에서 프로세스 3개를 순차 실행했다. 각 프로세스에서 준비 운동 2블록 후 30블록을 측정했다. 한 블록에 10개 항목을 한 번씩 넣고 프로세스 번호를 시드로 순서를 섞었다.
- `reload`는 `rt.clear_cache()`를 **측정 전에** 호출한 후 예상 횟수 1,000으로 공개 API의 준비 시간을 잰 값이다. 컨텍스트와 OS 파일 캐시는 유지했다. `cached`는 같은 정책을 미리 읽고 같은 타일 전치 계획을 새로 준비했다. `off`는 별도의 프로파일 비활성 Runtime에서 기본 커널을 준비했다. `default_calls`는 프로파일을 읽은 상태에서 횟수를 생략해 기본 커널이 선택되는지 확인했다.
- 각 계획을 만든 뒤 선택한 커널을 확인하고 한 번 실행해 전치 결과 전체를 NumPy와 정확히 비교했다. 결과 복사, 검증 및 해제는 시간에 포함하지 않았다. 측정 구간의 계획 360개와 예열 계획 24개를 확인했다. `expected_calls=1000`은 계획 선택에만 사용했다.
- `lookup`은 캐시된 `_axon_gpu.select()`를 200회 호출한 시간에 반복문 비용을 포함해 200으로 나눈 값이다. 나머지 항목은 파일 읽기, JSON 해석, 정책 검사, 장치·빌드 식별, 라이브러리 조회를 각각 따로 측정했다. 분리 측정값의 합이 전체 준비 시간과 같을 필요는 없다.
- 단위는 원자료 ns, 요약 µs다. 블록별 값을 프로세스별 중앙값으로 요약한 뒤 3개 중앙값의 중앙값을 보고했다. `position`은 블록 안의 실행 순서다. GPU 실행시간, OS 캐시가 비어 있는 상태, 프로세스 기동, 첫 CUDA 초기화, 부팅 간 변동, 다른 장치의 비용으로 확대 해석하지 않는다.

## 재집계

AXON 저장소 루트에서 다음을 실행한다. GPU가 없어도 된다.

```bash
d=benchmarks/gpu-preparation-20261227
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -B "$d/probe.py" --summarize "$d"/run{1,2,3}.csv | cmp - "$d/summary.csv"
```

## 재측정

현재 장치에서 [프로파일 생성 절차](../../docs/gpu-policy.ko.md)를 마친 뒤 FP32 1,024² 전치가 채택된 로컬 또는 검토 프로파일을 사용한다. 채택되지 않은 장치는 시험을 중단한다. 새 장치에서는 해당 시스템에 허용된 CPU와 GPU를 지정한다. 결과는 임시 디렉터리에 따로 보관한다.

```bash
set -e
d=benchmarks/gpu-preparation-20261227
out=$(mktemp -d)
export PYTHONPATH="$PWD/build"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for i in 1 2 3; do
  taskset -c 11 python3 -B "$d/probe.py" --policy confirmed.json --run "$i" > "$out/run$i.csv"
done
python3 -B "$d/probe.py" --summarize "$out"/run{1,2,3}.csv
```
