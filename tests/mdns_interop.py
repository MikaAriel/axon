"""Exercise AXON loopback IPv4 mDNS with Python zeroconf."""

from contextlib import ExitStack, contextmanager
import argparse
import secrets
import select
import socket
import subprocess
import sys
import time

try:
    from zeroconf import IPVersion, ServiceBrowser, ServiceInfo, ServiceStateChange, Zeroconf
except ModuleNotFoundError as exc:
    if exc.name != "zeroconf":
        raise
    print("SKIP Python zeroconf unavailable")
    sys.exit(77)

SERVICE_TYPE = "_axon-bulk._tcp.local."


def loopback():
    return Zeroconf(interfaces=["127.0.0.1"], ip_version=IPVersion.V4Only)


@contextmanager
def probe(*args):
    proc = subprocess.Popen(
        [probe_path, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
    )
    try:
        yield proc
    finally:
        try:
            proc.communicate(input=b"\n", timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, proc.args)


def expect(proc, expected):
    if not select.select([proc.stdout], [], [], 8)[0]:
        raise TimeoutError(f"no mDNS probe output for {expected!r}")
    line = proc.stdout.readline().decode().strip()
    if line != expected:
        raise AssertionError(f"expected {expected!r}, got {line!r}")


def wait_for(condition, description):
    deadline = time.monotonic() + 8
    while not condition():
        if time.monotonic() >= deadline:
            raise TimeoutError(description)
        time.sleep(0.02)


@contextmanager
def python_announcement(name, port, protocol):
    with ExitStack() as cleanup:
        zc = cleanup.enter_context(loopback())
        info = ServiceInfo(
            SERVICE_TYPE, f"{name}.{SERVICE_TYPE}", port=port, server=f"{name}.local.",
            addresses=[socket.inet_aton("127.0.0.1")],
            properties={"component": name, "protocol": protocol},
        )
        zc.register_service(info)
        cleanup.callback(lambda: zc.unregister_service(info))

        def update(host, ip, new_port, **properties):
            nonlocal info
            txt = dict(info.properties)
            txt.update({key.encode(): value.encode() for key, value in properties.items()})
            info = ServiceInfo(
                SERVICE_TYPE, info.name, port=new_port,
                addresses=[socket.inet_aton(ip)], properties=txt, server=host,
            )
            zc.update_service(info)

        yield update


def run(port, wrong_port):
    endpoint = f"127.0.0.1:{port}"
    name = f"axon-bulk-cpp-{secrets.token_hex(5)}"
    services = set()

    def track(name, state_change, **kwargs):
        action = services.discard if state_change == ServiceStateChange.Removed else services.add
        action(name.split(".", 1)[0])

    with loopback() as zc, ServiceBrowser(zc, SERVICE_TYPE, [track]):
        with probe("announce", name, endpoint) as proc:
            expect(proc, "READY")
            wait_for(lambda: name in services, "missing C++ announcement")
            info = zc.get_service_info(SERVICE_TYPE, f"{name}.{SERVICE_TYPE}")
            if (
                info is None
                or info.port != port
                or info.parsed_addresses() != ["127.0.0.1"]
                or info.properties.get(b"component") != name.encode()
                or info.properties.get(b"protocol") != b"axon.bulk.v1"
            ):
                raise AssertionError("unexpected AXON address or TXT record")
        wait_for(lambda: name not in services, "missing C++ goodbye")

        name = f"axon-bulk-py-{secrets.token_hex(5)}"
        with probe("browse", name) as proc:
            with python_announcement(name, wrong_port, "example.other.v1"):
                wait_for(lambda: name in services, "missing wrong-protocol test record")
                if select.select([proc.stdout], [], [], 1)[0]:
                    raise AssertionError("C++ accepted a different protocol")
            wait_for(lambda: name not in services, "missing Python goodbye")
            with python_announcement(name, port, "axon.bulk.v1") as update:
                expect(proc, f"UP {endpoint}")
                # Update SRV in place without withdrawing PTR. A hostname
                # change must not reuse the previous host's cached A record.
                host = f"{name}-next.local."
                update(host, "127.0.0.2", wrong_port)
                expect(proc, "DOWN")
                expect(proc, f"UP 127.0.0.2:{wrong_port}")
                # An A-only move, then an off-link address and a new valid one.
                update(host, "127.0.0.3", wrong_port)
                expect(proc, f"UP 127.0.0.3:{wrong_port}")
                update(host, "192.0.2.23", wrong_port)
                expect(proc, "DOWN")
                update(host, "127.0.0.4", wrong_port)
                expect(proc, f"UP 127.0.0.4:{wrong_port}")
                # An incompatible TXT update must revoke an active endpoint.
                update(host, "127.0.0.4", wrong_port, protocol="example.other.v1")
                expect(proc, "DOWN")
                update(host, "127.0.0.4", wrong_port, protocol="axon.bulk.v1", revision="2")
                expect(proc, f"UP 127.0.0.4:{wrong_port}")
                # Return to byte-for-byte identical TXT data while both records
                # may still be cached. A new revision must not be required.
                update(host, "127.0.0.4", wrong_port, protocol="example.other.v1")
                expect(proc, "DOWN")
                update(host, "127.0.0.4", wrong_port, protocol="axon.bulk.v1")
                expect(proc, f"UP 127.0.0.4:{wrong_port}")
                update(host, "127.0.0.4", wrong_port, revision="3")
                if select.select([proc.stdout], [], [], 1)[0]:
                    raise AssertionError("unrelated TXT metadata interrupted a valid endpoint")
            expect(proc, "DOWN")
    print("PASS loopback C++ and Python zeroconf mDNS add/update/remove, TXT filtering")


def reregister(port, count):
    """Keep one watcher across rapid goodbyes and identical registrations."""
    name = f"axon-bulk-repeat-{secrets.token_hex(5)}"
    with probe("browse", name) as proc:
        for cycle in range(count):
            with python_announcement(name, port, "axon.bulk.v1") as update:
                expect(proc, f"UP 127.0.0.1:{port}")
                update(f"{name}.local.", "127.0.0.1", port, protocol="example.other.v1")
                expect(proc, "DOWN")
            print(f"PASS registration {cycle + 1}/{count}", flush=True)
        if select.select([proc.stdout], [], [], 2)[0]:
            raise AssertionError("unexpected callback after final withdrawal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("probe")
    parser.add_argument("--reregister", type=int, help="run only the repeated registration stress test")
    args = parser.parse_args()
    probe_path = args.probe
    with socket.socket() as reserved, socket.socket() as wrong:
        reserved.bind(("127.0.0.1", 0))
        wrong.bind(("127.0.0.1", 0))
        if args.reregister is None:
            run(reserved.getsockname()[1], wrong.getsockname()[1])
        elif args.reregister > 0:
            reregister(reserved.getsockname()[1], args.reregister)
        else:
            parser.error("--reregister requires a positive count")
