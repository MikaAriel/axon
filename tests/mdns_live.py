"""Ephemeral TLS identity and two distinct loopback ports for the C++ test."""
from contextlib import closing
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile


def main():
    name = f"axon-bulk-test-{secrets.token_hex(5)}"
    with tempfile.TemporaryDirectory(prefix="axon-mdns-") as directory:
        cert, key = Path(directory) / "cert", Path(directory) / "key"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
             "ec_paramgen_curve:prime256v1", "-nodes", "-days", "1", "-subj",
             "/CN=axon-test", "-addext", f"subjectAltName=IP:127.0.0.1,DNS:{name}.local,DNS:{name}-fixed.local",
             "-keyout", key, "-out", cert],
            check=True,
        )
        other, other_key = Path(directory) / "other", Path(directory) / "other_key"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
             "ec_paramgen_curve:prime256v1", "-nodes", "-days", "1", "-subj",
             "/CN=other-service", "-addext", "subjectAltName=IP:127.0.0.1",
             "-keyout", other_key, "-out", other],
            check=True,
        )
        with closing(socket.socket()) as first, closing(socket.socket()) as second:
            ports = []
            for sock in (first, second):
                sock.bind(("127.0.0.1", 0))
                ports.append(str(sock.getsockname()[1]))
        subprocess.run([sys.argv[1], cert, key, *ports, name, other, other_key], check=True, timeout=60)


if __name__ == "__main__":
    main()
