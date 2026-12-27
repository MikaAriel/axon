#!/bin/bash
# Only AXON CPU measurement binaries on one logical CPU, no system changes.
set -euo pipefail
umask 077
cd -- "${0%/*}"
export PATH=/usr/bin:/bin
unset LD_PRELOAD LD_LIBRARY_PATH
test "$EUID" -ne 0
sha256sum --check --quiet binaries.sha256
test ! -e counters.csv
tmp=$(mktemp ./counters.XXXXXXXX.csv)
trap 'rm -f -- "$tmp"' EXIT
echo 'round,workload,kernel,iterations,operations,columns,frame_bytes,simultaneous,elapsed_ns,checksum,event,status,errno,raw,enabled_ns,running_ns,scaled,group,scope,semantics,hint' > "$tmp"
for round in 1 2 3; do
    groups=(cpu l1d)
    sizes=(31 32 33 64)
    matrices=(37 127 128 129)
    if (( round == 2 )); then
        groups=(l1d cpu)
        sizes=(64 33 32 31)
        matrices=(129 128 127 37)
    fi
    for group in "${groups[@]}"; do
        for bits in 32 64; do
            for size in "${sizes[@]}"; do
                taskset -c 3 build/axon_counters --group "$group" --workload gemv --precision "$bits" \
                    --columns "$size" --iterations 20000 | sed -e '1d' -e "s/^/$round,/" >> "$tmp"
            done
            for size in "${matrices[@]}"; do
                taskset -c 3 build/axon_counters --group "$group" --workload gemm --precision "$bits" \
                    --columns "$size" --iterations 500 | sed -e '1d' -e "s/^/$round,/" >> "$tmp"
            done
        done
    done
done
test "$(wc -l < "$tmp")" -eq 193
sha256sum --check --quiet binaries.sha256
mv -- "$tmp" counters.csv
sha256sum counters.csv
cut -d, -f12 counters.csv | sort | uniq -c
