# Linux CPU 프레임 직접 작성

생산자가 목적지 배열을 인수로 받으면 마지막 공유 메모리 위치에 값을 직접 쓸 수 있다. 별도 프로세스에 같은 프레임을 보내야 할 때 사용하는 선택 기능이다. 이미 완성된 배열을 복사하는 생산자라면 그 복사 비용이 남는다. 한 프로세스 안에서 동일 배열을 계속 쓸 수 있다면 먼저 `prepare_matmul`이나 `prepare_chain`으로 주소를 고정한다.

## Python

```python
import numpy as np
import axon
from axon_frames import FrameWriter

shape = (8192, 7)
writer = FrameWriter(shape, np.float32, budget_bytes=1 << 20)
rt = axon.Runtime(device="cpu")
a = np.ones((7, 32), dtype=np.float32)
b = np.ones((32, 7), dtype=np.float32)
plan = rt.prepare(lambda x, a, b: (x @ a) @ b, np.zeros(shape, np.float32),
                  a, b, constants=(1, 2), expected_calls=32)
pool = axon.BufferPool(shape[0] * shape[1] * 4, slots=1)
out = pool.empty(shape, dtype=np.float32)

def produce(dst):
    dst.fill(2)  # 실제 생산자는 이 배열을 직접 채운다.

with writer.publish(produce, tag=b"batch-1") as fd:
    x = writer.read(fd, tag=b"batch-1")
plan(x, out=out)
np.testing.assert_array_equal(out, np.full_like(out, 448))
```

- 한 번 준비한 `FrameWriter`는 형상, 네이티브 FP32 또는 FP64, 파일별 예산만 보관한다. 파일마다 새 Linux memfd를 할당한다. 예산은 헤더 40 B, 선택적인 태그와 8 B 정렬 패딩, 배열 바이트를 합한 상한이다. 동시 발행 파일, 읽기 매핑, 임시 배열과 프로세스 전체 메모리는 별도로 관리한다.
- 생산자는 콜백 안에서 모든 값을 유한한 수로 채운다. 배열이나 슬라이스를 보관하면 쓰기 봉인을 걸 수 없어 발행이 실패한다. 입력은 발행 전 NaN으로 채우고 생산 후와 읽기 시 모두 유한성을 검사한다. 이 비용과 페이지 할당 비용은 남는다.
- `fd`는 블록 안에서 빌린다. 직접 닫지 않는다. 프로세스 간에는 파일 디스크립터 전달 기능을 사용하고 수신 측이 받은 사본은 읽은 뒤 닫는다. 리더가 같은 형상, 자료형, 태그, 파일 유형·소유자·길이·봉인을 확인하고 읽기 전용 매핑을 만든다. 반환 배열과 그 뷰는 매핑의 수명을 유지한다. 태그는 소비자가 기대하는 프레임과 대조하는 바이트열이다.
- 이전 입력 매핑을 유지한 채 다음 프레임을 발행할 수 있다. 출력 풀 블록은 다음 계산에서 덮어쓴다. 동시 실행에는 별도 계획과 출력 배열을 사용한다.

## C++ 생산자

C++20에서 `axon::memory`에 링크하고 기존 `Frame::sealed`의 생산자 콜백으로 최종 저장소를 채운다. 아래 프레임은 C++용 원시 행 포맷이다. Python `FrameWriter`에는 자체 헤더와 태그가 있으므로 포맷 호환성을 가정하지 않는다.

```cpp
#include <axon/memory/frame.hpp>
#include <array>
#include <cstring>

auto make_frame() {
    using Row = std::array<float, 7>;
    return axon::bulk::Frame::sealed(8192 * sizeof(Row), [](std::span<std::byte> dst) {
        Row row{};
        for (std::size_t i = 0; i < 8192; ++i) {
            row.fill(static_cast<float>(i));
            std::memcpy(dst.data() + i * sizeof(Row), row.data(), sizeof(Row));
        }
    });
}
```

콜백이 반환하면 쓰기 뷰가 만료된다. 이후 `frame.duplicate_fd()`로 얻은 디스크립터는 호출자가 닫는다.

## 비교 측정

```sh
python3 -B tools/benchmark_cpu_frames.py frames.json --rows 1148550 --bits 32 --blocks 12 --tile-rows 8192
python3 -B tools/benchmark_cpu_frames.py frames.json --verify
```

CPU 휠을 설치한 환경에서 실행한다. 작업자마다 새 프로세스와 동일한 FP32 또는 FP64 가중치, 출력 풀 하나를 사용한다. 생성되는 작은 정수와 입력 시드는 같은 블록의 모든 방식에 동일하다. `snapshot`은 완성한 배열을 `fallocate`와 `pwritev`로 memfd에 저장한다. 메모리 C API와 같은 시스템 호출을 사용하는 Python 기준 구현이다. `direct`는 그 배열을 최종 매핑에 직접 쓴다. 두 방식 모두 같은 파일 봉인, 태그와 유한성 검사, 디스크립터 전달과 두 단계 행렬곱을 거친다. 선택형 `direct_chunked`는 여기에 행 분할까지 적용해 중간 행렬을 줄인다. 분할 효과는 `direct`와 따로 비교한다.

총시간은 원본 정수 생성부터 수신 작업자의 최종 출력 배열 쓰기까지다. 내용 생성, 메타데이터 작성, 입력 채우기, 포장과 생산자 검증, 전달, 수신 검증, 계산 시간을 원자료에 남긴다. 작업자 시작, 계획 준비, 정답 대조, 출력의 발신자 반환은 제외한다. 첫 프레임은 별도로 표시하며 이후 블록마다 실행 순서를 교대한다. 모든 입력·출력의 바이트 해시를 정수 연산 기준과 비교한다. 오프라인 검증기는 저장된 지문과 순서·시간 합산·방식 간 해시를 재검사한다.

`snapshot_copy_bytes`는 포장 시 복제되는 행렬의 크기로 계산한다. 각 작업자의 최대 RSS와 전체 측정 동안 생산자의 최대 RSS는 Linux의 KiB 단위다. 공유 페이지 중복과 검사 작업을 포함할 수 있으므로 단순 합계를 물리 메모리로 해석하지 않는다. 12블록이면 최근접 순위 p99가 최댓값이다. 장기 지연 판단에는 표본을 늘려야 한다.

같은 포장 비용을 지불하는 NumPy 대조군을 추가하려면 아래처럼 실행한다. `--with-numpy`는 `snapshot`과 같은 입력·출력 및 검증 절차에 중간 버퍼를 재사용하는 두 번의 `np.matmul(out=...)`을 적용한다. `--profile auto`는 AXON CPU 공급자 결정을 활성화한다. 휠의 기본 내장 커널과 선택형 BLAS 빌드를 비교할 때는 서로 다른 출력 경로를 사용한다.

```sh
python tools/benchmark_cpu_frames.py comparison.json --rows 1148550 \
    --bits 32 --blocks 32 --profile auto --with-numpy
python tools/benchmark_cpu_frames.py comparison.json --verify
```
