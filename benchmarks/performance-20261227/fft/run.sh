#!/bin/bash
# From AXON root: bash benchmarks/performance-20261227/fft/run.sh BUILD FFTW_PREFIX > local.csv
set -eu
build=$(realpath "$1")
prefix=$(realpath "$2")
lib="$prefix/lib/x86_64-linux-gnu"
here=$(dirname "$0")
exe=$(mktemp "$here/.rfft.XXXXXXXX")
trap 'rm -- "$exe"' EXIT
g++ -std=c++20 -O3 -DNDEBUG -Iinclude -I"$prefix/include" "$here/rfft.cpp" \
    -L"$build" -L"$lib" -laxon_math -lfftw3f -o "$exe"
export LD_LIBRARY_PATH="$build:$lib"
echo 'cpu,n,run,pair,first,axon_kernel,fftw_version,calls,axon_setup_ns,fftw_setup_ns,axon_ns,fftw_ns,axon_max_abs,fftw_max_abs'
for run in 0 1 2 3; do
    for n in 256 1024 4096; do taskset -c "${CPU:-11}" "$exe" "$n" "$run"; done
done
