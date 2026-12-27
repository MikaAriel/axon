#!/usr/bin/env bash
# Integration tests never inherit a DB endpoint or access a configured DSN.
set -euo pipefail
umask 077
exe=$1
engine=$2
base=$(mktemp -d /tmp/axon-extra.XXXXXXXX)
server_pid=
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill -TERM "$server_pid" 2>/dev/null || true
        wait "$server_pid" || true
    fi
    rm -rf -- "$base"
}
trap cleanup EXIT

run() {
    local -a plugin=()
    if [[ -n "${AXON_TEST_MARIADB_PLUGIN_DIR:-}" ]]; then
        plugin=(MARIADB_PLUGIN_DIR="$AXON_TEST_MARIADB_PLUGIN_DIR")
    fi
    env -i PATH="$PATH" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" HOME="$base" "${plugin[@]}" \
        "$exe" "$engine" "$base" "$@"
}
case "$engine" in
    duckdb)
        run
        exit ;;
    odbc)
        [[ -f "${AXON_TEST_SQLITE_ODBC:-}" ]] || exit 77
        run "$AXON_TEST_SQLITE_ODBC"
        exit ;;
    adbc)
        [[ -f "${AXON_TEST_SQLITE_ADBC:-}" ]] || exit 77
        run "$AXON_TEST_SQLITE_ADBC"
        exit ;;
    mysql)
        root=${AXON_TEST_MYSQL_ROOT:-}
        server=$root/sbin/mysqld
        client=$root/bin/mysql
        extra=(--mysqlx=OFF --secure-file-priv=NULL)
        ;;
    mariadb)
        root=${AXON_TEST_MARIADB_ROOT:-}
        server=$root/sbin/mariadbd
        client=$root/bin/mariadb
        extra=()
        ;;
    *) exit 2 ;;
esac
[[ -n "$root" && -x "$server" && -x "$client" && $(id -u) != 0 ]] || exit 77
export HOME="$base"
sock=$base/server.sock
opts=(--no-defaults --basedir="$root" --datadir="$base/data")
if [[ "$engine" == mariadb ]]; then
    "$root/bin/mariadb-install-db" "${opts[@]}" --auth-root-authentication-method=normal \
        --skip-test-db >"$base/install.log" 2>&1 || { cat "$base/install.log"; exit 1; }
else
    "$server" "${opts[@]}" "${extra[@]}" --initialize-insecure >"$base/install.log" 2>&1 ||
        { cat "$base/install.log"; exit 1; }
fi
"$server" "${opts[@]}" "${extra[@]}" --socket="$sock" --skip-networking \
    --pid-file="$base/server.pid" --tmpdir="$base" >"$base/server.log" 2>&1 &
server_pid=$!
for ((i=0;i<300;++i)); do
    kill -0 "$server_pid" 2>/dev/null || break
    if [[ -S "$sock" ]] && "$client" --no-defaults --protocol=socket --socket="$sock" --user=root \
        -e "CREATE DATABASE axon_test" >"$base/client.log" 2>&1; then
        run
        exit
    fi
    sleep 0.1
done
cat "$base/server.log" "$base/client.log"
exit 1
