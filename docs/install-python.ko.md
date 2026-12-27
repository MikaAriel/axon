# Linux에서 Python CPU 모듈 설치하기

배포 패키지 이름은 `axon-runtime`이고 Python 코드에서는 `import axon`으로 불러온다. 아래 명령은 AXON 소스 루트에서 실행한다. Linux, CPython 3.10 이상과 같은 버전의 개발 헤더, C++23 컴파일러가 필요하다. 빌드와 실행에는 NumPy 2.x를 사용한다.

## 소스에서 설치

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
python -m pip check
python -I -B tests/wheel_smoke.py
```

빌드 백엔드와 NumPy 헤더는 격리된 빌드 환경에 설치한다. 작은 보드에서는 `CMAKE_BUILD_PARALLEL_LEVEL=1`로 설정해 동시에 실행하는 컴파일러 수를 제한할 수 있다. 대상 CPU와 Python 버전에 맞는 빌드 의존성도 필요하다. 이 절차로 ARMv6 호환성을 보장하지 않는다.

확장 모듈과 같은 빌드의 `libaxon_math.so`, 실행 정책 보조 모듈을 함께 설치한다. 내장 CPU 커널과 로컬 작업자를 활성화한다. CUDA, 외부 BLAS 공급자, oneTBB, gRPC, C++ SDK가 필요하다면 [CMake 빌드](python.ko.md#빌드와-설치)를 사용한다. 같은 환경에서 다른 AXON 빌드가 먼저 로드되지 않도록 기존 `PYTHONPATH`와 라이브러리 경로를 확인한다.

```python
import axon
import numpy as np

runtime = axon.Runtime()
a = np.arange(192, dtype=np.float32).reshape(64, 3)
b = np.array([1, 2, -1], dtype=np.float32)
out = np.empty(64, dtype=np.float32)
plan = runtime.prepare_matmul(a, b, out, expected_calls=100)
for _ in range(100):
    plan.execute()
np.testing.assert_array_equal(out, a @ b)
```

## 배포 파일을 만들고 별도 환경에서 시험

```bash
OUT=$(mktemp -d)
python3 -m venv "$OUT/builder"
"$OUT/builder/bin/python" -m pip install build
CMAKE_BUILD_PARALLEL_LEVEL=2 "$OUT/builder/bin/python" -m build --outdir "$OUT/dist"
python3 -m venv "$OUT/consumer"
"$OUT/consumer/bin/python" -m pip install "$OUT"/dist/*.whl
"$OUT/consumer/bin/python" -m pip check
"$OUT/consumer/bin/python" -I -B tests/wheel_smoke.py
```

이 명령은 소스 배포본을 만든 뒤 그 안의 파일만 사용해 wheel을 빌드한다. [scikit-build-core 설정](https://scikit-build-core.readthedocs.io/en/latest/reference/configs.html#sdist-inclusion-mode)에 따라 [배포 파일 목록](../pyproject.toml)에 있는 소스만 포함한다. 장치별 측정 파일과 개발용 환경은 제외한다. [CMake 설치 구성 요소](https://cmake.org/cmake/help/latest/command/install.html)로 Python 설치 대상을 분리했다. 일반 CMake SDK 설치 방식은 유지한다.

wheel은 빌드한 Linux 플랫폼과 CPython ABI용이다. 다른 아키텍처에서 사용할 때는 해당 대상으로 다시 빌드하고, 배포할 환경의 시스템 C 및 C++ 라이브러리 버전을 확인한다. [설치 시험](../tests/wheel_smoke.py)은 설치된 파일 목록과 FP32·FP64 고정 메모리 풀, 행렬·벡터 곱, 실수 FFT의 결과를 검사한다. [준비 비용과 반복 실행 시간](benchmark-python-total.ko.md)은 별도로 측정할 수 있다.

## CI에서 설치 파일 만들기

[CPU 및 ARM 검사](../.github/workflows/ci.yml)는 Linux x86-64에서 최소 C++ SDK와 CPython 3.12용 CPU 패키지를 각각 빌드한다. 패키지는 소스 배포본에서 wheel을 다시 빌드한 뒤 빈 가상 환경에 설치해 검사한다. 워크플로를 수동 실행하거나 태그를 푸시했을 때만 성공한 작업의 압축 파일과 `SHA256SUMS`를 GitHub Actions 아티팩트로 보관한다. PyPI 등록은 수행하지 않는다. ARMv6 작업은 컴파일과 링크만 검사한다.
