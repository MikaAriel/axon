#!/usr/bin/env bash
# One-day mTLS identities for an isolated two-host RDMA test.
set -euo pipefail
umask 077
if [[ $# != 2 ]]; then
    echo "Usage: bash tests/rdma_certs.sh SERVER_IPV4 NEW_OUTPUT_DIR" >&2
    exit 2
fi

ip=$1
octet='(0|[1-9][0-9]{0,2})'
if ! [[ $ip =~ ^$octet\.$octet\.$octet\.$octet$ ]] ||
   (( BASH_REMATCH[1] == 0 || BASH_REMATCH[1] == 127 || BASH_REMATCH[1] >= 224 ||
      BASH_REMATCH[2] > 255 || BASH_REMATCH[3] > 255 || BASH_REMATCH[4] > 255 )); then
    echo "Expected a unicast fabric IPv4 address" >&2
    exit 2
fi

output=$2
[[ $output = /* ]] || output=./$output
mkdir -- "$output"
cd -- "$output"
trap 'rm -f -- ca.key ca.pem ca.srl leaf.csr leaf.ext' EXIT
mkdir server client
key_options=(-newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes)
openssl req -x509 "${key_options[@]}" -days 1 -subj /CN=axon-rdma-test-ca \
    -addext 'basicConstraints=critical,CA:TRUE,pathlen:0' -addext 'keyUsage=critical,keyCertSign' \
    -keyout ca.key -out ca.pem
for role in server client; do
    cp ca.pem "$role/ca.pem"
    openssl req -new "${key_options[@]}" -subj "/CN=axon-rdma-test-$role" \
        -keyout "$role/key.pem" -out leaf.csr
    printf '%s\n' 'basicConstraints=critical,CA:FALSE' 'keyUsage=critical,digitalSignature' \
        "extendedKeyUsage=${role}Auth" > leaf.ext
    if [[ $role == server ]]; then
        echo "subjectAltName=IP:$ip" >> leaf.ext
    fi
    openssl x509 -req -in leaf.csr -CA ca.pem -CAkey ca.key -CAcreateserial \
        -days 1 -extfile leaf.ext -out "$role/cert.pem"
done
