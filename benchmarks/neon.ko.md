# ARM NEON 레지스터 재사용 검증 · 2026-12-25

[양수 전방 채우기](../src/math.cpp)의 명시적 `Kernel::neon` 경로를 측정했다. ARM의 기본 C API는 이전과 같은 C++ 경로를 사용한다. 실물 보드의 처리 시간, 전력, 캐시 적중률은 미측정이다.

## 관찰과 변경

기존 루프는 인접한 두 열마다 입력과 직전 출력 벡터를 읽었다. 첫 행에서만 필요한 시드 보정도 같은 루프에 있었다. 첫 행을 분리하고 이후 두 행씩 처리한다. 첫 번째 결과 벡터를 레지스터에 보관한 상태에서 다음 행을 계산한다. 각 결과는 원래 위치에 쓴다. 마지막 한 행과 홀수 열은 따로 처리한다.

- ARMv7 GCC 13.3의 두 행 루프에서 첫 번째 `vbsl`의 결과 `q8`이 두 번째 `vbsl`의 입력이 된다. AArch64에서는 `bsl`의 첫 결과 `v0`이 다음 `bsl`로 전달된다. 두 루프 모두 벡터 임시값의 스택 저장은 관찰되지 않았다.
- AArch64에서는 열 방향 반복을 두 번씩 펼쳤다. ARMv7에서 같은 두 묶음을 명시적으로 펼친 후보는 주소 계산이 늘어 32×257의 추적 수가 38,485에서 41,491로 증가해 채택하지 않았다.
- 32×257에서 두 대상 모두 벡터 읽기 명령이 8,192회에서 6,272회로 23.4% 줄었다. 벡터 쓰기는 4,096회로 동일했다. 15쌍의 행마다 128개의 중간 벡터를 재사용했다. 메모리 버스 트래픽은 측정하지 않았다.
- `math.o`의 `.text`는 ARMv7에서 2,436 → 2,728 B, AArch64에서 2,256 → 2,816 B로 늘었다.

## 실행 추적

GCC 13.3, Release, QEMU user 8.2.2의 단일 게스트 명령 단위 실행 블록을 셌다. [검증 프로그램](../tests/arm_math_bench.cpp)에서 고정된 입력과 시드, 세 칸의 행 패딩으로 한 번 호출했다. 변경 전후의 각 출력을 독립적으로 열 단위로 대조했다. 표는 `math.cpp`의 코드 주소 범위만 포함하며 검증 로직, 외부 함수와 동적 로더는 제외한다. 열 간격은 8 B다.

| 행 × 열 | ARMv7 Cortex-A7 전 → 후 | AArch64 Cortex-A53 전 → 후 |
|---|---:|---:|
| 1 × 3 | 331 → 311 | 182 → 173 |
| 1 × 257 | 2,357 → 1,829 | 1,449 → 1,440 |
| 32 × 8 | 2,994 → 1,876 | 1,782 → 1,152 |
| 32 × 256 | 58,794 → 38,084 | 33,774 → 23,844 |
| 32 × 257 | 59,374 → 38,485 | 34,096 → 23,986 |
| 33 × 257 | 61,215 → 39,527 | 35,150 → 24,373 |
| 64 × 17 | 10,478 → 6,555 | 6,120 → 3,817 |
| 4 × 2,945 | 85,832 → 59,295 | 50,307 → 42,921 |

추적 수는 사이클이나 실기에서 완료된 명령 수를 보장하지 않는다. 짧은 입력에는 기본 경로가 유리할 수도 있다. 변경 전 빌드에서 1×3 기본 C++ 경로는 각각 307회와 157회였다.

## 재현

AXON 루트에서 GCC 13 교차 도구와 대상 libc를 설치한 뒤 Bash로 실행한다. 필요하면 `flags`에 도구 체인의 `--sysroot`를 추가하고 `qemu`의 `-L` 경로를 변경한다. 변경 전 소스는 아래 보관한 NEON 부분을 복원한다.

```bash
set -eu
out=$(mktemp -d)
cp src/math.cpp "$out/after.cpp"
python3 - "$out/before.cpp" <<'PY'
from pathlib import Path
import sys
code = Path("src/math.cpp").read_text()
old = Path("benchmarks/neon.ko.md").read_text().split("\n```cpp\n")[1].split("\n```")[0]
Path(sys.argv[1]).write_text(code[:code.index("#ifdef AXON_MATH_NEON")] +
                             old + "\n\n" + code[code.index("Kernel default_kernel()"):])
PY
sha256sum "$out"/*.cpp
for arch in arm aarch64; do
    if [[ $arch == arm ]]; then
        t=arm-linux-gnueabihf; cpu=cortex-a7
        flags=(-march=armv7-a -mfloat-abi=hard -mfpu=vfpv3-d16)
    else
        t=aarch64-linux-gnu; cpu=cortex-a53
        flags=()
    fi
    flags+=(-mtune="$cpu" -std=c++23 -O3 -DNDEBUG -Iinclude)
    "$t-g++-13" "${flags[@]}" -c tests/arm_math_bench.cpp -o "$out/bench.o"
    for variant in before after; do
        f="$out/$arch-$variant"
        "$t-g++-13" "${flags[@]}" -fPIC -c "$out/$variant.cpp" -o "$f.o"
        "$t-g++-13" "${flags[@]}" -no-pie -Wl,-Map="$f.map" "$out/bench.o" "$f.o" -o "$f"
        "$t-objdump" -dC "$f.o" > "$f.asm"
        range=$(awk -v path="$f.o" '$1==".text" && $4==path {print $2"+"$3}' "$f.map")
        test -n "$range"
        for size in 1x3 1x257 32x8 32x256 32x257 33x257 64x17 4x2945; do
            "qemu-$arch" -cpu "$cpu" -L "/usr/$t" -one-insn-per-tb -d exec,nochain \
                -dfilter "$range" -D "$f-$size.log" "$f" neon "${size%x*}" "${size#*x}"
            grep -c '^Trace' "$f-$size.log"
        done
    done
done
```

같은 셸에서 32×257 실행 로그의 명령 주소를 역어셈블 결과와 연결한다. 이 빌드에는 128비트 벡터 두 개를 한 번에 읽거나 쓰는 명령이 없었다.

```bash
python3 - "$out" <<'PY'
from pathlib import Path
import re, sys
for obj in sorted(Path(sys.argv[1]).glob("*-*.o")):
    lines = obj.with_suffix(".map").read_text().splitlines()
    start, = [int(s[1], 16) for s in map(str.split, lines)
              if len(s) == 4 and s[0] == ".text" and s[3] == str(obj)]
    asm = {int(m[1], 16): m[2] for s in obj.with_suffix(".asm").read_text().splitlines()
           if (m := re.match(r"\s*([0-9a-f]+):\t[^\t]+\t(.+)", s))}
    log = obj.with_name(obj.stem + "-32x257.log").read_text()
    ins = [asm[int(pc, 16) - start] for pc in re.findall(r"Trace \d+: .*?\[[^/]+/([0-9a-f]+)/", log)]
    print(obj.stem, len(ins), sum(bool(re.match(r"vld1\.64|ldr\s+q", i)) for i in ins),
          sum(bool(re.match(r"vst1\.64|str\s+q", i)) for i in ins))
PY
```

실물 보드에서는 `axon_arm_math_bench baseline 32 257 1000`과 `axon_arm_math_bench neon 32 257 1000`을 번갈아 실행할 수 있다. 반복 횟수를 지정하면 전체 경과 시간을 ns로 출력한다.

<details>
<summary>변경 전 NEON 구현과 소스 식별자</summary>

- 변경 전 SHA-256 `8cc52861770eac2d3bc16f066fbd1cd3ba445c6103c576d9b5dd4f347b4c927e`
- 변경 후 SHA-256 `da44ef5aaad1fa3444d3958b24c4d5c86467fcddfb91bb7944cc73d6593c7f80`

```cpp
#ifdef AXON_MATH_NEON
#if defined(__arm__) && defined(__GNUC__) && !defined(__clang__)
[[gnu::target("fpu=neon")]]
#endif
void fill_contiguous_neon(const axon_i64_view_v1& v, const i64* seed,
                          i64* __restrict__ output) noexcept {
    // Validation bounds the accessed spans by PTRDIFF_MAX, including on ARMv7.
    const std::size_t rows = v.rows, cols = v.cols;
    const std::size_t pitch = v.row_stride_bytes / width;
    const auto zero = vdupq_n_s64(0);
    for (std::size_t t = 0; t < rows; ++t) {
        const auto* row = v.data + t * pitch;
        auto* dest = output + t * cols;
        const auto* previous = t ? dest - cols : seed;
        std::size_t col = 0;
        for (; col + 1 < cols; col += 2) {
            const auto value = vld1q_s64(row + col);
#if defined(__aarch64__)
            const auto nonpositive = vcleq_s64(value, zero);
#else
            // ARMv7 NEON has no signed 64-bit comparison. The top bit of
            // ((x - 1) | x) tests x <= 0 with unsigned wrap, even at INT64_MIN.
            const auto bits = vreinterpretq_u64_s64(value);
            const auto sign = vorrq_u64(vsubq_u64(bits, vdupq_n_u64(1)), bits);
            const auto nonpositive = vreinterpretq_u64_s64(
                vshrq_n_s64(vreinterpretq_s64_u64(sign), 63));
#endif
            auto prior = previous ? vld1q_s64(previous + col) : zero;
            if (!t) prior = vbicq_s64(prior, vshrq_n_s64(prior, 63));
            vst1q_s64(dest + col, vbslq_s64(nonpositive, prior, value));
        }
        if (col < cols) {
            const i64 prior = previous ? previous[col] : 0;
            dest[col] = row[col] > 0 ? row[col] : (prior > 0 ? prior : 0);
        }
    }
}
#endif
```

</details>
