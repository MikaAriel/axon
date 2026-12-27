#!/usr/bin/env bash
# Compare the published base with only the staging transport changes applied.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
base=a43d6bf20dfd0e2d15a7271d278ce2537884e7dc
output=${1:?supply a new output directory}
mkdir "$output"
output=$(cd "$output" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
cd "$root"
mkdir "$scratch/base"
git archive "$base" | tar -x -C "$scratch/base"
cp -a "$scratch/base" "$scratch/session"
files=(proto/bulk.proto src/peer.cpp src/server.cpp src/shm.cpp src/rdma.cpp
       src/net/shm.hpp src/net/rdma.hpp src/net/staging.hpp)
for file in "${files[@]}"; do
    cp "$file" "$scratch/session/$file"
done
(cd "$scratch/session" && sha256sum "${files[@]}" tests/integration.cpp bulk.example.yaml tests/run.sh) > "$output/sources.sha256"

build() {
    local src="$scratch/$1" out="$scratch/build-$1"
    # Keep the timed region intact and emit individual samples after the CPU clock stops.
    python3 - "$src/tests/integration.cpp" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
source = path.read_text()
sizes = "{MiB/16, MiB/4, MiB, 4*MiB, 16*MiB}"
assert source.count(sizes) == 1
source = source.replace(sizes, "{MiB/16}")
start = source.index('    std::cout << "path,bytes,n,p50_us,p99_us,')
source = source[:start] + source[source.index("    for (std::size_t n", start):]
start = source.index("            std::ranges::sort(samples);", start)
end = source.index("        };", start)
source = source[:start] + r"""
            int call = 0;
            for (double sample : samples)
                std::cout << name << ',' << n << ',' << ++call << ','
                          << static_cast<std::uint64_t>(sample * 1000 + 0.5) << ',' << cpu_us << '\n';
""" + source[end:]
path.write_text(source)
PY
    cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
        -DAXON_WITH_BULK=ON -DAXON_WITH_RDMA=OFF -DAXON_WITH_LOCAL=ON \
        -DAXON_WITH_MDNS=OFF -DAXON_WITH_PYTHON=OFF -DAXON_WITH_TBB=OFF \
        -DAXON_WITH_OPENBLAS=OFF -DAXON_WITH_ONEMKL=OFF -DAXON_WITH_CUDA=OFF
    cmake --build "$out" --target integration --parallel 3
}
build base &
base_pid=$!
build session &
session_pid=$!
status=0
wait "$base_pid" || status=1
wait "$session_pid" || status=1
if ((status)); then exit 1; fi

echo 'pair,position,revision,path,bytes,call,elapsed_ns,sender_cpu_us_per_frame' > "$output/raw.csv"
for pair in {1..10}; do
    order=(base session)
    if (( pair % 2 == 0 )); then order=(session base); fi
    position=0
    for revision in "${order[@]}"; do
        position=$((position+1))
        src="$scratch/$revision"
        bash "$src/tests/run.sh" "$scratch/build-$revision/integration" "$src/bulk.example.yaml" bench \
            | sed "s/^/$pair,$position,$revision,/" >> "$output/raw.csv"
    done
done
python3 "$root/benchmarks/shm-session-20261227/summarize.py" "$output/raw.csv" > "$output/summary.csv"
