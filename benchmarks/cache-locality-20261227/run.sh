#!/bin/bash
# Run from the AXON repository root. The caller supplies an allowed CPU.
set -euo pipefail
test "$#" = 1
cpu=$1
test -d "/sys/devices/system/cpu/cpu$cpu"
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
flags=(-O3 -DNDEBUG -std=c++23 -fPIC -fno-fast-math -ffp-contract=off -Iinclude -Isrc)
if [[ $(uname -m) = x86_64 ]]; then flags+=(-march=x86-64 -mtune=generic -DAXON_WITH_AVX512=1); fi
src=benchmarks/cache-locality-20261227/stride.cpp
g++ "${flags[@]}" src/math.cpp src/matmul.cpp "$src" -o "$dir/stride"
{
    uname -mr
    g++ -dumpfullversion
    sha256sum "$dir/stride" | cut -d' ' -f1
    for path in /sys/devices/system/cpu/cpu"$cpu"/cache/index*; do
        [[ $(cat "$path/type") == Data && $(cat "$path/level") == 1 ]] || continue
        for k in size number_of_sets ways_of_associativity coherency_line_size; do
            echo "$k=$(cat "$path/$k")"
        done
    done
} >&2
taskset -c "$cpu" "$dir/stride"
