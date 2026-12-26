#!/usr/bin/env bash
# Package a standalone AXON_WITH_BULK=OFF build after testing it.
# Optional third argument is the LICENSE of the exact OpenBLAS source tree.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 build-dir output.tar.gz [OpenBLAS-LICENSE]" >&2
    exit 2
fi
build=$(realpath "$1")
out=$(realpath -m "$2")
if [[ -e "$out" || -e "$out.sha256" ]] || ! grep -q '^AXON_WITH_BULK:BOOL=OFF$' "$build/CMakeCache.txt"; then
    echo "Use a new output filename and a standalone build without Bulk" >&2
    exit 2
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
stage="$work/axon"
cmake --install "$build" --prefix "$stage"
libdir=$(dirname "$(find "$stage" -type f -name libaxon_math.so -print -quit)")
test -f "$libdir/cmake/axon/axonConfig.cmake"
test -x "$stage/bin/axon_profile"
if [[ $# = 3 ]]; then
    test -s "$3"
    grep -q '^AXON_WITH_OPENBLAS:STRING=ON$' "$build/CMakeCache.txt"
    install -Dm644 "$build/libaxon_openblas.so" "$libdir/libaxon_openblas.so"
    install -Dm644 "$3" "$stage/share/licenses/OpenBLAS/LICENSE"
fi
tar -C "$work" -czf "$work/board.tar.gz" axon
install -Dm644 "$work/board.tar.gz" "$out"
(cd "$(dirname "$out")" && sha256sum "$(basename "$out")") > "$out.sha256"
