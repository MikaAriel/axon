#!/usr/bin/env bash
# Run from the repository root with FIFO 50 and mlock available to this user.
set -euo pipefail
bench=${1:?Usage: measure.sh /path/to/axon_rt_followup_bench NEW_OUTPUT_DIRECTORY}
destination=${2:?Need a new output directory}
test -x "$bench"
mkdir -- "$destination"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
for condition in tight regular single memory network; do
    freshness=2000 cpus=1,2,3 count=3 load=none
    case "$condition" in
        tight) freshness=750 ;;
        single) cpus=1 count=1 ;;
        memory|network) cpus=1,2 count=2 load=$condition ;;
    esac
    seq=0
    for us in 0 300 300 0; do
        seq=$((seq+1))
        tag=$destination/$condition-$seq
        prefix=()
        if [[ "$load" != none ]]; then
            prefix=(python3 -B tools/rt_competing_load.py --cpu 3 --load "$load"
                    --output "$tag-load.json" --)
        fi
        "${prefix[@]}" python3 -B tools/rt_followup.py run --bench "$bench" \
            --worker-cpu 0 --target vm --cpus "$cpus" --counts "$count" --period-us 1000 \
            --guard-us 100 --freshness-us "$freshness" --collect-us "$us" --iterations 10000 \
            --required --rt --load "$load" --output "$tag.json"
        python3 -B tools/rt_followup.py check "$tag.json" --require-joint
    done
done
python3 -B "$(dirname "$0")/verify.py" --summarize "$destination"
