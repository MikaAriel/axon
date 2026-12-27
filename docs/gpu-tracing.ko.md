# GPU 진단 도구

[`tools/trace_gpu_plan.py`](../tools/trace_gpu_plan.py)는 한 경로의 실행 구간과 출력 검증 결과를 기록한다. 프로파일러를 켠 실행은 진단용이다. 장치별 실행 정책은 별도의 [벤치마크](gpu-policy.ko.md)로 검증한다.

## 배치 전송 추적

CUDA와 Python 모듈을 빌드한 뒤 같은 환경에서 실행한다. NVTX 브리지는 선택 사항이다. 네이티브 작업자 구간을 보려면 브리지를 빌드하고 절대 경로로 지정한다.

```bash
c++ -O2 -shared -fPIC -I/usr/local/cuda/include tools/trace_gpu_nvtx.cpp -ldl -o nvtx.so
export AXON_TRACE_NVTX_LIBRARY="$PWD/nvtx.so"
export OPENBLAS_NUM_THREADS=1
python3 tools/trace_gpu_plan.py --probe --op batch --variant events --batch 8 --warmup 2 --calls 8
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output axon-events \
    python3 tools/trace_gpu_plan.py --op batch --variant events --shape 128 128 128 \
    --batch 8 --warmup 2 --calls 8
```

`--probe`는 CUDA 작업을 실행하지 않고 도구 유무와 실행 명령을 출력한다. `--op batch`는 FP32 고정 가중치와 두 슬롯을 사용한다. `--batch`는 요청당 입력 행렬 수이고 `--calls`는 예열 후 요청 수다. `staged`, `pinned`, `events`를 비교할 때는 보고서 이름을 각각 다르게 둔다. 실제 전송 경로는 JSON의 `plan.transfer`에서 확인한다. 요청한 경로 대신 예비 경로를 사용했다면 출력이 맞아도 `candidate_unavailable`로 표시한다.

| 구간 | 확인할 동작 |
| --- | --- |
| `axon_reserve_worker` | 백그라운드 작업자와 배치용 버퍼 준비 |
| `axon_batch_submit` · `axon_pipeline_snapshot` | 제출과 입력 복사 |
| `axon_pipeline_enqueue` | 작업자의 H2D, 행렬곱, D2H 제출과 슬롯 재사용 |
| `axon_pipeline_drain` | 마지막 슬롯 완료 대기 |
| `axon_wait_and_publish` | 호출자 대기와 Python 출력 배열로 게시 |
| `axon_verify` | 전체 요소를 호스트 기준값과 비교 |

호출자와 작업자 구간은 서로 겹칠 수 있다. GPU의 실행 순서와 중첩은 Nsight Systems의 CUDA 스트림에서 확인한다. `submit_wait_ns`는 요청별 제출부터 대기와 게시가 끝날 때까지의 시간이다. `plan`의 `snapshot_ns`, `queue_ns`, `worker_ns`, `gil_reacquire_ns`, `publish_ns`는 마지막 요청에 대한 값이다. 매 요청마다 입력 부호를 바꾸고 출력 전체를 NaN으로 채운 뒤 예열까지 전부 검사한다.

## Nsight Compute 카운터

장치마다 가능한 카운터가 다르다. [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)의 지표 조회 결과를 같은 GPU의 측정 명령에 사용한다.

```bash
ncu --query-metrics --query-metrics-mode all --devices 0 > metrics.txt
python3 tools/trace_gpu_plan.py --probe --device 0 --op batch --variant events \
    --batch 8 --warmup 2 --calls 8 --metric-query metrics.txt
```

출력의 `commands.ncu`와 `commands.export_csv`를 차례로 실행한다. 카운터는 장치에서 조회된 후보 중 선택한다. 내보내기는 긴 형식의 `--page details --print-units base --print-metric-name name --csv`를 사용한다. 권한 오류가 발생하면 표준 오류를 보존한다. 도구는 서버의 권한이나 설정을 변경하지 않는다.

```bash
python3 tools/trace_gpu_plan.py --ncu-csv axon-batch-events-f32-gpu0-b8.csv
```

- `ncu_scope`와 `ncu_includes_warmup`을 확인한다. 네이티브 작업자의 `axon_pipeline_enqueue`에는 예열도 포함된다. 위 예에서 예열 2회와 본시험 8회의 모든 출력과 캡처 범위를 확인한 경우에만 `--verified-results 80`을 추가한다. 이 값은 출력 행렬 개수다. 캡처가 일부에 그치거나 다른 작업이 섞였다면 정규화하지 않는다.
- `l2_reads`는 같은 출처와 읽기 연산의 적중 섹터 합을 요청 섹터 합으로 나눈다. 요청이 0이면 `hit_ratio`는 `null`이다. 일부 커널에서 분자나 분모가 누락됐거나 적중이 요청을 초과하면 해당 비율을 생략한다.
- `dram.total_bytes`는 모든 대상 커널에서 확인한 DRAM 읽기와 쓰기 바이트의 합이다. 입력 또는 출력 복사량과는 다르다. `dram.bytes_per_result`에는 확인된 출력 개수가 필요하다. `per_launch`의 레지스터, 로컬 접근, 활성 워프는 `kernels` 순서다.
- `metric_rows_present`는 숫자가 있는 행을 확인했다는 뜻이다. 필요한 지표가 모두 유효한지 `unavailable_metrics`와 개별 집계값을 함께 확인한다. 권한 거부, 미지원, 도구 부재, 오류, 빈 자료는 각각 `counter_permission_denied`, `unsupported`, `profiler_unavailable`, `profiler_error`, `no_metrics`로 구분한다. 확인할 수 없는 결과를 0으로 대체하지 않는다.

GPU가 없는 환경에서는 NumPy를 설치하고 `python3 tests/trace_gpu_plan_test.py`로 출력 검사와 카운터 집계 규칙을 시험할 수 있다.

## 상대 시각으로 배치 구간 내보내기

위의 `nsys profile` 명령이 출력한 AXON JSON을 포함한 로그를 `events.log`에 보관한 경우 다음 명령으로 배치, 슬롯과 전송 횟수를 대조한다.

```bash
nsys export --type sqlite --output events.sqlite axon-events.nsys-rep
python3 -B tools/summarize_gpu_timeline.py events.sqlite events.log > events.json
```

[GB10 비교표](../benchmarks/gpu-followup-20261227/timeline.json)에는 예열도 포함된다. H2D 전송과 커널 실행의 겹친 구간은 전송 스트림 한 개와 계산 스트림 한 개를 사용하는 이 시험에 한해 합산한다. 지표 목록 조회 자체가 거부되면 `--metric-query`도 권한 거부 상태를 반환한다.
