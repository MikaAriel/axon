"""CPU SDK-contract tests. Explicit --nixl uses two local NIXL agents."""
import ctypes
from dataclasses import replace
import gc
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import axon_fabric_vendor as vendor

ADMIT = dict(enabled=True, trusted_peer=True, verified_route=True)


class Stub:
    """No driver or networking. Enforce control ordering and simulate progress."""
    @staticmethod
    def nixl_agent_config(**kwargs):
        assert kwargs == {"backends": ["UCX"], "enable_listen_thread": False}
        return kwargs

    class nixl_agent:
        def __init__(self, name, config):
            self.name = name
            self.backends = config["backends"]
            self.posts = 0
            self.complete = False

        def register_memory(self, regions, *, mem_type, backends):
            assert mem_type == "DRAM" and backends == ["UCX"]
            self.local = regions[0][:3]
            return regions

        def get_partial_agent_metadata(self, regions, *, inc_conn_info, backends):
            assert inc_conn_info and backends == ["UCX"] and regions[0][:3] == self.local
            return self.name.encode()

        def add_remote_agent(self, metadata):
            return metadata

        def get_xfer_descs(self, desc, *, mem_type):
            assert mem_type == "DRAM"
            return desc

        def initialize_xfer(self, op, local, remote, peer, *, backends):
            assert backends == ["UCX"] and local[0] == self.local
            return op, local[0], remote[0]

        def transfer(self, handle):
            self.posts += 1
            return "PROC"

        def check_xfer_state(self, handle):
            if not self.complete:
                self.complete = True
                return "PROC"
            op, (local, size, _), (remote, _, _) = handle
            dst, src = (local, remote) if op == "READ" else (remote, local)
            ctypes.memmove(dst, src, size)
            return "DONE"

        def release_xfer_handle(self, handle):
            assert self.posts == 1 and self.complete

        def remove_remote_agent(self, peer):
            return True

        def deregister_memory(self, regions, *, backends):
            assert backends == ["UCX"] and regions[0][:3] == self.local


def exchange(operation):
    a, b = bytearray(range(64)), bytearray(reversed(range(64)))
    expected = bytes(b if operation == "READ" else a)
    initiator = vendor.NixlUcx("axon-initiator-" + operation, a, **ADMIT)
    target = vendor.NixlUcx("axon-target-" + operation, b, **ADMIT)
    grant = target.offer("axon-initiator-" + operation, operation)
    initiator.post("axon-target-" + operation, operation, grant)
    until = time.monotonic() + 10
    while (receipt := initiator.poll()) is None:
        if time.monotonic() > until:
            raise TimeoutError("NIXL completion unconfirmed")
        time.sleep(0.001)
    initiator.close()
    target.confirm(receipt)
    target.close()
    if a != expected or b != expected:
        raise RuntimeError("wrong NIXL transfer result")


class Contract(unittest.TestCase):
    def setUp(self):
        fake = patch.object(vendor.importlib, "import_module", return_value=Stub)
        self.load = fake.start()
        self.addCleanup(fake.stop)

    def test_guards(self):
        for key in ADMIT:
            with self.assertRaises(PermissionError):
                vendor.NixlUcx("disabled", bytearray(4), **{**ADMIT, key: False})
        for data in (b"read-only", bytearray(), memoryview(bytearray(8))[::2]):
            with self.assertRaises(ValueError):
                vendor.NixlUcx("bad", data, **ADMIT)
        self.load.assert_not_called()

    def test_exchange(self):
        for operation in ("READ", "WRITE"):
            exchange(operation)

    def test_leases(self):
        buf = bytearray(4)
        a = vendor.NixlUcx("a", buf, **ADMIT)
        b = vendor.NixlUcx("b", bytearray(b"test"), **ADMIT)
        offer = b.offer("a", "READ")
        for invalid in (replace(offer, size=3), replace(offer, operation="WRITE"),
                        replace(offer, exporter="other"), replace(offer, address=0)):
            with self.assertRaises(ValueError):
                a.post("b", "READ", invalid)
        a.post("b", "READ", offer)
        self.assertIsNone(a.poll())
        with self.assertRaises(BufferError):
            buf.extend(b"x")
        for agent in (a, b):
            with self.assertRaises(RuntimeError):
                agent.close()
        with self.assertRaises(RuntimeError):
            a.post("b", "READ", offer)
        lease = weakref.ref(a)
        del a
        gc.collect()
        a = lease()
        receipt = a.poll()
        self.assertEqual(receipt, a.poll())
        with self.assertRaises(ValueError):
            b.confirm(replace(receipt, lease=b"stale"))
        b.confirm(receipt)
        b.close()
        a.close()
        a.close()
        buf.extend(b"x")
        self.assertEqual(buf, b"testx")

    def test_quarantine(self):
        a = vendor.NixlUcx("a", bytearray(4), **ADMIT)
        b = vendor.NixlUcx("b", bytearray(4), **ADMIT)
        a.post("b", "WRITE", b.offer("a", "WRITE"))
        with patch.object(a._agent, "check_xfer_state", return_value="ERR"):
            with self.assertRaises(RuntimeError):
                a.poll()
        for agent in (a, b):
            self.assertIn(agent, vendor._registered)
            with self.assertRaises(RuntimeError):
                agent.close()
        self.assertEqual(a._agent.posts, 1)

    def test_release_refusal(self):
        a = vendor.NixlUcx("a", bytearray(4), **ADMIT)
        b = vendor.NixlUcx("b", bytearray(4), **ADMIT)
        a.post("b", "READ", b.offer("a", "READ"))
        self.assertIsNone(a.poll())
        with patch.object(a._agent, "release_xfer_handle", side_effect=RuntimeError("busy")):
            with self.assertRaises(RuntimeError):
                a.poll()
        with self.assertRaises(RuntimeError):
            a.close()
        b.confirm(a.poll())
        a.close()
        b.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--nixl"]:
        os.environ["UCX_TLS"] = "self,sm"
        exchange("READ")
        exchange("WRITE")
        print("nixl_ucx_local_dram=passed bytes=64")
    else:
        unittest.main()
