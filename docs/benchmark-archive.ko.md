# 벤치마크 원자료와 SDK

SDK와 Python wheel에는 실행에 필요한 파일만 설치한다. 코드 저장소의 [측정 목록](../benchmarks/PROFILES.md), 원자료, 결과표와 재현 코드는 그대로 유지한다. [실행 정책](../profiles/)은 측정 자료와 별도로 검토해 배포한다. ZIP을 읽거나 풀어도 실행 정책을 바꾸지 않는다.

## 자료 없이 소스 받기

Git 서버가 부분 복제를 지원하면 빌드에 필요한 경로만 가져올 수 있다.

```bash
git clone --filter=blob:none --sparse https://github.com/MikaAriel/axon.git
cd axon
git sparse-checkout set cmake include proto python src tools tests profiles
cmake -S . -B build -DAXON_WITH_BULK=OFF -DBUILD_TESTING=OFF
cmake --build build --parallel 2
```

측정 목록 검증이나 전체 시험을 실행할 때는 `git sparse-checkout disable`로 나머지 자료도 받는다. [설치 방법](packaging.ko.md)에는 모듈별 의존성과 SDK를 사용하는 예제가 있다.

## 별도 ZIP 생성과 검증

전체 체크아웃의 루트에서 실행한다. Python 표준 라이브러리와 Git을 사용한다.

```bash
mkdir -p dist
python3 tools/benchmark_archive.py pack dist/axon-evidence.zip
python3 tools/benchmark_archive.py verify dist/axon-evidence.zip --compare
sha256sum dist/axon-evidence.zip
```

- 기본 범위는 Git이 추적하는 `benchmarks/`의 작업 트리 파일이다. 커밋 전인 파일도 검증하려면 두 명령에 `--include-untracked`를 추가한다. 무시된 미추적 파일과 저장소 밖의 시험 디렉터리는 포함하지 않는다.
- 생성 명령은 기존 파일을 덮어쓰지 않는다. 이름 순서, ZIP 항목 시간과 권한을 정규화하고 원자료의 내용은 그대로 유지한다. 압축 라이브러리 버전이 다르면 ZIP 자체의 해시가 달라질 수 있다.
- `verify`는 각 항목의 길이와 SHA-256을 다시 계산해 ZIP 내부의 `MANIFEST.json`과 비교한다. `--compare`는 체크아웃의 파일 목록과 내용까지 확인한다. 내부 목록만으로 게시자의 신원을 검증할 수 없으므로 외부에서 받은 ZIP은 신뢰하는 배포본의 체크섬과도 비교한다.
- CI의 태그·수동 실행은 `axon-evidence`에 ZIP과 체크섬을 보관한다. SDK와 wheel은 별도 결과물이다. 과거 Git 이력과 원자료의 링크는 유지된다.

## 구현별 기록

- [기본 CPU 계획과 NumPy 비교](../benchmarks/gemm-default-20261227/README.md)
- [내장 AVX2 대형 행렬곱](../benchmarks/gemm-avx2-20261227/REPORT.ko.md)
- [64 KiB 전송과 세션 재사용](../benchmarks/shm-session-20261227/README.md)
