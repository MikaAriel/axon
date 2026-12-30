#!/usr/bin/env bash
set -euo pipefail
bindir=$(pg_config --bindir 2>/dev/null) || exit 77
[[ -x "$bindir/initdb" && -x "$bindir/pg_ctl" ]] || exit 77
if [[ $(id -u) == 0 ]]; then echo "initdb requires an unprivileged user"; exit 77; fi
umask 077
base=$(mktemp -d /tmp/axon-db.XXXXXXXXXX)
cleanup() {
    if [[ -f "$base/data/postmaster.pid" ]]; then
        "$bindir/pg_ctl" -D "$base/data" -m fast -w stop >/dev/null
    fi
    rm -rf -- "$base"
}
trap cleanup EXIT
"$bindir/initdb" -D "$base/data" --auth-local=trust --auth-host=reject -E UTF8 --no-locale >/dev/null
"$bindir/pg_ctl" -D "$base/data" -l "$base/database.log" \
    -o "-c listen_addresses='' -k $base -p 55439 -c max_connections=12" -w start >/dev/null
# No inherited libpq endpoint, service file, role or startup options.
env -i AXON_DB_FIXTURE="$base" PATH="$PATH" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" "$1" "${@:2}" "$base"
