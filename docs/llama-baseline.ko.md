# llama.cpp 단일 프로세스 기준 측정

[실험 도구](../tools/benchmark_llama.cpp)는 로컬 GGUF와 설치된 llama.cpp 공유 라이브러리로
텍스트 추론 한 건을 실행한다. 네트워크, 모델 다운로드, 서버, AXON 커널 호출은 없다.
이 도구의 수치만으로 AXON의 생성 속도나 정확도를 판단할 수 없다.

## 빌드와 실행

설치된 바이너리와 같은 리비전의 공개 헤더를 사용한다. 구조체가 값으로 전달되므로
함수 이름만 일치해도 ABI가 다를 수 있다. 사용한 인터페이스는 llama.cpp
[`llama.h`](https://github.com/ggml-org/llama.cpp/blob/cb295bf59663cd3577389315636772f4060bd1f5/include/llama.h)와
[`ggml-backend.h`](https://github.com/ggml-org/llama.cpp/blob/cb295bf59663cd3577389315636772f4060bd1f5/ggml/include/ggml-backend.h)에서 확인할 수 있다.

아래 변수는 같은 버전의 헤더 모음, 공유 라이브러리 디렉터리, 신뢰하는 CPU 백엔드
디렉터리와 CUDA 플러그인 파일, 비교할 단일 GGUF 파일을 가리킨다. 라이브러리 파일에
버전 접미사만 있는 설치에서는 `-l` 옵션 대신 해당 파일의 경로를 지정한다.

```bash
mkdir -p build-llama
g++ -std=c++17 -O2 -I"$HEADERS" tools/benchmark_llama.cpp \
  -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" -lllama -lggml -lggml-base -o build-llama/baseline
digest=$(sha256sum "$MODEL" | cut -d' ' -f1)
for trial in 1 2 3; do
  for n in 32 128; do
    build-llama/baseline --model "$MODEL" --model-sha256 "$digest" \
      --backends "$BACKENDS" --cuda "$CUDA_PLUGIN" --gpu-layers 99 --threads 1 \
      --trial "$trial" --input-tokens "$n"
  done
done
```

`--model-sha256`는 호출자가 계산한 식별값이다. 도구는 형식만 확인한다.
비교 전후에 같은 원본 파일의 해시를 확인한다. 로더 진단은 표준 오류에 남으며
개인 경로가 포함될 수 있다. 공개 기록에는 표준 출력의 JSON만 사용한다.

## 조건과 기록

- 한 번에 한 시퀀스, 문맥 256, 배치·마이크로배치 128을 요청한다. 별도 예열은 없다.
  각 길이와 회차에 새 프로세스를 사용한다. 운영체제 파일 캐시는 유지될 수 있다.
- 정수열을 이어 쓰는 합성 문장을 토큰화하여 앞 32개 또는 128개 ID만 사용한다.
  채팅 템플릿은 적용하지 않는다. 매번 최댓값을 고르는 greedy 방식은 난수를 사용하지 않아
  `seed=0`은 표기용이며 `seed_applied=false`다. 종료 토큰도 기록하며 16개까지 생성한다.
- `gpu_layers_requested`와 `gpu_layers_reported`는 각각 요청과
  [로더 진단](https://github.com/ggml-org/llama.cpp/blob/cb295bf59663cd3577389315636772f4060bd1f5/src/llama-model.cpp#L1511-L1524)의
  수치다. `gpu_free_*_bytes`는 장치 전체의 시점별 가용량이다. 프로세스의 최대 사용량이나
  개별 커널 실행 증거로 해석하지 않는다. CPU 전용 실행은 `--cuda`를 빼고
  `--gpu-layers 0`으로 지정한다. 이 경우 가용량 조회를 생략하여 0으로 기록한다.
- 체크포인트 해시, 양자화 형식 `ftype`, 입력 ID 전부, 생성 개수, 샘플러, 스레드 수,
  오프로딩과 문맥 조건을 확인한 뒤 비교한다. `output_ids`의 불일치도 함께 보고한다.

| 측정값 | 포함 범위 |
|---|---|
| `setup_ns` | 프로그램 본문 시작부터 백엔드 준비, 모델 적재, 문맥 생성과 동기화까지 |
| `prefill_ns`, `prefill_tps` | 전체 입력의 첫 `llama_decode`와 동기화. 분자는 실제 입력 토큰 수 |
| `ttft_ns`, `cold_ttft_ns` | 요청 시작부터 문장 생성·토큰화, prefill, 첫 토큰 선택과 바이트 변환까지. 후자는 준비 시간도 포함 |
| `decode_ns`, `decode_tps` | 첫 토큰부터 마지막 토큰까지 15개 간격. 각 평가·동기화·샘플링·바이트 변환 포함 |
| `request_ns`, `request_tps` | 준비된 문맥에서 요청 전체. 분자는 출력 16개 |
| `cold_e2e_ns`, `cold_e2e_tps` | 준비와 요청을 합산. 분자는 출력 16개. 프로세스 생성, 결과 직렬화와 종료는 제외 |
| `eval_ns`, `token_interval_ns` | 동기화한 모델 평가 시간과 출력 토큰별 경과 시간 원본. 첫 원소는 각각 prefill과 TTFT |
