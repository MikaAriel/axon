#!/usr/bin/env bash
# Run from a checkout with history for the baseline and with a fresh output path.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
ax=$(cd "$here/../../.." && pwd)
build=$(cd "${1:?CMake build directory required}" && pwd)
mkdir -- "${2:?new output directory required}"
out=$(cd "$2" && pwd)
cd "$ax"
base=46820173b01cf758861d1eb8872308944d117e44
cpus=${CPUS:-$(python3 -IB -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:2])))')}
repeat=${REPEATS:-3}
[[ "$repeat" =~ ^[1-9][0-9]*$ ]]
run=(nice -n 16 taskset -c "$cpus")
flags=(-std=c++23 -O3 -DNDEBUG -Iinclude -I"$out")
git show "$base":include/axon/db/window.hpp >"$out/before_window.hpp"
"${run[@]}" g++ "${flags[@]}" -Iinclude/axon/db "$here/window.cpp" -o "$out/window"
for ((i=1; i<=repeat; ++i)); do
    "${run[@]}" "$out/window" >"$out/window-$i.csv"
done
"${run[@]}" python3 -IB "$here/summary.py" "$out"/window-[0-9]*.csv >"$out/window-summary.csv"
cat "$out/window-summary.csv"

if [[ "${WINDOW_ONLY:-0}" == 1 ]]; then exit 0; fi
pq=${PQ_INCLUDE:-$(pg_config --includedir)}
git show "$base":src/db/drivers/postgresql.cpp >"$out/pg-old.inc"
cp src/db/drivers/postgresql.cpp "$out/pg-new.inc"
flags+=(-fPIC -fno-fast-math -Isrc/db/drivers -I"$pq" -DAXON_WITH_POSTGRESQL=1 -DAXON_WITH_SQLITE=1)
"${run[@]}" g++ "${flags[@]}" -DAXON_BENCH_PREVIOUS=1 -c "$here/pg_driver.cpp" -o "$out/pg-old.o"
"${run[@]}" g++ "${flags[@]}" -DAXON_WITH_PG_BYTESWAP=1 -c "$here/pg_driver.cpp" -o "$out/pg-new.o"
"${run[@]}" g++ "${flags[@]}" -c "$here/pg.cpp" -o "$out/pg.o"
"${run[@]}" g++ "$out/pg-old.o" "$out/pg-new.o" "$out/pg.o" "$build/libaxon_db.a" \
    -l:libpq.so.5 -l:libsqlite3.so.0 -pthread -o "$out/pg"
for ((i=1; i<=repeat; ++i)); do
    "${run[@]}" unshare --user --map-current-user --net --keep-caps -- \
        env -i PATH=/usr/bin:/bin LC_ALL=C /bin/bash tests/db.sh "$out/pg" >"$out/pg-$i.csv"
done
"${run[@]}" python3 -IB "$here/summary.py" "$out"/pg-[0-9]*.csv >"$out/pg-summary.csv"
cat "$out/pg-summary.csv"
