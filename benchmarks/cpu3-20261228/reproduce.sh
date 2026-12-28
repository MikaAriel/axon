#!/usr/bin/env bash
# Run from the source root using the candidate's tools. All paths are local CPU builds.
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "usage: bash $0 OUTPUT BASE_WHEEL_DIR FINAL_WHEEL_DIR BASE_DUAL_DIR FINAL_DUAL_DIR" >&2
    exit 2
fi
mkdir "$1"
dest=$(realpath "$1")
mkdir "$dest"/{calls,frames,narrow}
base=$(realpath "$2")
final=$(realpath "$3")
base_dual=$(realpath "$4")
final_dual=$(realpath "$5")
python=${PYTHON:-python3}
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
for lib in "$base" "$final" "$base_dual" "$final_dual"; do
    test -f "$lib/_axon_runtime.py"
done
function run_cpu_test {
    local cpu=$1 lib=$2
    shift 2
    PYTHONPATH="$lib" chrt -i 0 nice -n 19 taskset -c "$cpu" "$python" -B "$@"
}
for role in base final; do
    lib=$base
    if [[ $role == final ]]; then lib=$final; fi
    run_cpu_test 24 "$lib" tools/benchmark_cpu_boundary.py "$dest/probe-$role.json" --probe
    run_cpu_test 24 "$lib" tools/benchmark_cpu_boundary.py "$dest/calls/$role-counters.jsonl" \
        --cases small square --lifecycle --counts 1000 --counters
done
for trial in 's1 300 6' 's2 512 6' 's3 888 12'; do
    read -r session seed pairs <<< "$trial"
    raw="$dest/calls/$session.json.gz"
    run_cpu_test 24 "$final" tools/paired_cpu_calls.py "$raw" --base "$base" --candidate "$final" \
        --lifecycle --seed "$seed" --pairs "$pairs"
    "$python" -B tools/paired_cpu_calls.py "$raw" --check
done
for role in base final; do
    for tag in grid focus dual grid64; do
        lib=$base
        if [[ $role == final ]]; then lib=$final; fi
        flags=()
        kind=focus
        case "$tag" in
            grid) kind=grid ;;
            grid64) kind=grid; flags=(--bits 64) ;;
            dual)
                flags=(--blas)
                lib=$base_dual
                if [[ $role == final ]]; then lib=$final_dual; fi ;;
        esac
        path="$dest/narrow/$role-$tag"
        PYTHONPATH="$lib" nice -n 19 taskset -c 25 "$python" -B tools/benchmark_cpu_provider.py \
            --narrow "$kind" --deadline-ns 50000000 --output "$path.json" --csv "$path.csv" "${flags[@]}"
        "$python" -B tools/benchmark_cpu_provider.py --verify "$path.json" --csv "$path.check"
        cmp "$path.csv" "$path.check"
    done
done
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Iinclude benchmarks/cpu3-20261228/compare_stride.cpp \
    -L"$final" -Wl,-rpath,"$final" -laxon_math -o "$dest/stride"
for trial in 1 2; do
    nice -n 19 taskset -c 25 "$dest/stride" > "$dest/stride$trial.csv"
done
for scenario in "s1 wheel base 13581 16 1148550" "s1 wheel final 13581 16 1148550" \
                "s2 wheel final 13582 16 1148550" "s2 wheel base 13582 16 1148550" \
                "s1 medium base 13581 24 94240" "s1 medium final 13581 24 94240" \
                "s1 dual base 13581 32 1148550" "s1 dual final 13581 32 1148550"; do
    read -r session label role seed blocks rows <<< "$scenario"
    lib=$base
    tiles=()
    profile=off
    if [[ $role == final ]]; then lib=$final; tiles=(1024 4096 8192 32768); fi
    if [[ $label == dual ]]; then
        profile=auto
        lib=$base_dual
        if [[ $role == final ]]; then lib=$final_dual; tiles=(4096); fi
    fi
    run_cpu_test 26 "$lib" tools/benchmark_cpu_frames.py "$dest/frames/$session-$label-$role.json" \
        --seed "$seed" --rows "$rows" --bits 32 --blocks "$blocks" --profile "$profile" \
        --with-numpy --compute-tiles "${tiles[@]}"
done
mkdir "$dest/alignment"
for seed in {700..705}; do
    order=(base final)
    if ((seed%2)); then order=(final base); fi
    for role in "${order[@]}"; do
        lib=$base
        if [[ $role == final ]]; then lib=$final; fi
        run_cpu_test 24 "$lib" benchmarks/cpu3-20261228/address_control.py "$seed" \
            >"$dest/alignment/$role-$seed.jsonl"
    done
done
