# Timing-only companion to the PMU run. Execute from a fresh reproduction directory.
set -euo pipefail
export PYTHONPATH="$PWD/build${PYTHONPATH:+:$PYTHONPATH}"
mkdir total
measure_total() {
    local name=$1
    shift
    python3 -B source/tools/benchmark_python_total.py --cpu 3 --rounds 6 --json "$@" > "total/$name.json"
    python3 -B source/tools/benchmark_python_total.py --check "total/$name.json"
}
measure_total square --rows 128 --k 128 --cols 128 --counts 30 256 --packing
measure_total tail --rows 128 --k 128 --cols 127 --counts 30 --packing
measure_total short32 --rows 256 --k 3 --cols 1 --counts 1 64 4000
measure_total short64 --rows 256 --k 3 --cols 1 --precision 64 --counts 64 4096 --batch 4
