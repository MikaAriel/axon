# CPU 자동 보정 진단

2026-12-27 UTC. Linux x86-64 Xeon E5-2696 v4 KVM, FP32 128³ 행렬곱. 4라운드, 단일 부팅, CPU 미고정. [추정 결과](break-even.csv)는 기존 실행의 검증된 최초 측정 자료에서 계산했다. 독립 부팅 검증이나 장치별 공유 정책으로 사용하지 않는다. 실험용 CMake 빌드에는 OpenBLAS·oneMKL 모듈이 있고 별도 CPU wheel에는 포함하지 않았다. 측정 파일의 바이너리·도구 식별자를 기준으로 비교한다.

- [다시 준비](replan-latest.json)는 19·20·21·1,000회씩 두 묶음으로 112개 프로세스를 실행했다. 1,000회 조건의 첫 묶음으로 [비용](replan-costs.json)을 추정했다.
- [같은 계획 유지](held-latest.json)는 10·500회씩 두 묶음으로 88개 프로세스를 실행했다. 500회 두 묶음을 같은 계획으로 처리한 총 1,000회의 [비용](held-costs.json)을 추정했다.
- 추정 손익분기점 8,776회와 8,406회는 건당 시간과 고정비가 유지된다는 가정 아래 계산한 값이다. 해당 횟수에서 새로 실측하지 않았다. 두 추정치는 실제 관측 횟수·부팅·배열 배치와 환경이 일치하는 경우에만 탐색 여부를 정하는 참고 자료다.

AXON 소스 루트에서 `D`를 이 자료의 절대 경로로 지정한다.

```bash
python3 -B tools/benchmark_python_total.py --check "$D/replan-latest.json"
python3 -B tools/benchmark_python_total.py --check "$D/held-latest.json"
python3 -B tools/benchmark_python_total.py --tuning-costs "$D/replan-latest.json" --counts 1000 --tune-kernels | cmp - "$D/replan-costs.json"
python3 -B tools/benchmark_python_total.py --tuning-costs "$D/held-latest.json" --counts 500 --tune-kernels | cmp - "$D/held-costs.json"
```
