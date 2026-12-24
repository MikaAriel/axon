#!/usr/bin/env bash
# Opt-in Peer/Server transfer on one host through its RDMA fabric address.
set -euo pipefail
if [[ ! -v AXON_RDMA_GRPC_PORT ]]; then
    echo "SKIP RDMA integration (set AXON_RDMA_GRPC_PORT to enable)"
    exit 77
fi
args=("${AXON_RDMA_SMOKE_IPV4:?missing fabric IPv4}"
      "${AXON_RDMA_GRPC_PORT:?missing gRPC port}"
      "${AXON_RDMA_SMOKE_PORT:?missing RDMA port}")

tmpdir=$(mktemp -d)
server_pid=
cleanup() {
    if [[ -n $server_pid ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" || true
    fi
    if [[ -f $tmpdir/server.log ]]; then cat "$tmpdir/server.log"; fi
    rm -r -- "$tmpdir"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
bash "$(dirname "$0")/rdma_certs.sh" "$AXON_RDMA_SMOKE_IPV4" "$tmpdir/tls"
"$1" server "${args[@]}" "$tmpdir/tls/server" >"$tmpdir/server.log" &
server_pid=$!
deadline=$((SECONDS + 10))
until [[ -f $tmpdir/server.log ]] && grep -q '^AXON LISTENING' "$tmpdir/server.log"; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "RDMA server did not become ready" >&2
        exit 1
    fi
    sleep 0.05
done
# The gRPC endpoint and certificates are valid. A different RDMA port
# must fail in Hello before a frame can be submitted on another route.
wrong_port=$((10#${args[2]} % 65535 + 1))
if "$1" client "${args[0]}" "${args[1]}" "$wrong_port" "$tmpdir/tls/client" >"$tmpdir/mismatch.log" 2>&1 ||
   ! grep -q '^AXON FAIL required transport was not negotiated' "$tmpdir/mismatch.log"; then
    cat "$tmpdir/mismatch.log" >&2
    echo "RDMA port mismatch did not fail negotiation as expected" >&2
    exit 1
fi
echo "PASS RDMA port mismatch rejected"
"$1" client "${args[@]}" "$tmpdir/tls/client" || exit 1
status=0
wait "$server_pid" || status=$?
server_pid=
if (( status != 0 )); then
    echo "RDMA server exited with status $status" >&2
    exit 1
fi
