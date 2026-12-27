#!/bin/bash
set -euo pipefail
umask 077
cd -- "${0%/*}"
g++ -std=c++23 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -march=x86-64 -mtune=generic \
    -Wall -Wextra -Wpedantic -Iaxon/include stride.cpp -Lbuild -laxon_math \
    -Wl,-rpath,'$ORIGIN/build' -o stride
sha256sum stride.cpp stride build/libaxon_math.so > binary.sha256
for seed in 1701 8902 65523 9194 38761 22342; do
    taskset -c 3 ./stride "$seed" > "stride-$seed.csv"
done
sha256sum --check --quiet binary.sha256
sha256sum stride-*.csv > raw.sha256
