#!/usr/bin/env bash
# Launch an isolated receiver with a fresh UDS directory and test-only TLS identity.
set -euo pipefail
bin=$1
yaml=$2
dir=$(mktemp -d /tmp/axon-e2e-XXXXXXXX)
cleanup() {
    if [[ -n ${server:-} ]]; then
        touch "$dir/stop"
        wait "$server" || true
    fi
    rm -rf -- "$dir"
}
trap cleanup EXIT
umask 077
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 1 \
    -subj /CN=axon-test -addext 'subjectAltName=IP:127.0.0.1' \
    -keyout "$dir/key" -out "$dir/cert" 2>"$dir/openssl.log"
port=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")
if [[ ${3:-} == parallel ]]; then
    "$bin" parallel "$yaml" "$dir" "$port"
    exit 0
fi
"$bin" serve "$yaml" "$dir" "$port" &
server=$!
for i in {1..250}; do
    if [[ -e "$dir/ready" ]]; then break; fi
    kill -0 "$server"
    sleep 0.02
done
test -e "$dir/ready"
extra=()
if [[ -n ${4:-} ]]; then extra=(127.0.0.1 "${@:4}"); fi
"$bin" "${3:-test}" "$yaml" "$dir" "$port" "${extra[@]}"
touch "$dir/stop"
wait "$server"
server=
