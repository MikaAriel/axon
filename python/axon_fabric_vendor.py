"""Opt-in, single-use NIXL/UCX registration and asynchronous READ or WRITE.

Metadata and acknowledgements belong on an authenticated, confidential control
channel. Each agent name must be unique for the session. The caller verifies
the peer, route and lease, fences GPU producers and grants exclusive buffer
access through completion. No socket listener, discovery or pickle exchange.
"""
import ctypes
from dataclasses import dataclass
import importlib
import importlib.util
import re
import secrets
import sys
import threading


def nixl_discoverable() -> bool:
    """Package presence only. Does not import the native SDK or probe a route."""
    return importlib.util.find_spec("nixl") is not None


@dataclass(frozen=True, repr=False)
class Offer:
    exporter: str
    initiator: str
    operation: str
    lease: bytes
    memory: str
    address: int
    size: int
    device: int
    metadata: bytes


@dataclass(frozen=True, repr=False)
class Receipt:
    exporter: str
    initiator: str
    operation: str
    lease: bytes


def _receipt(offer):
    return Receipt(offer.exporter, offer.initiator, offer.operation, offer.lease)


def _name(name):
    if type(name) is not str or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name):
        raise ValueError("invalid NIXL agent name")


def _region(data):
    # A memoryview also prevents bytearray resizing. For torch, retain the
    # detached tensor/storage. The caller may not resize the underlying storage.
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(data, torch.Tensor):
        if not data.is_contiguous() or data.device.type not in ("cpu", "cuda"):
            raise ValueError("expected a dense, contiguous CPU or CUDA tensor")
        value = data.detach()
        kind = "VRAM" if value.is_cuda else "DRAM"
        return value, kind, value.data_ptr(), value.numel() * value.element_size(), max(0, value.get_device())
    view = memoryview(data)
    if view.readonly or not view.c_contiguous or not view.nbytes:
        raise ValueError("expected a nonempty writable contiguous CPU buffer")
    return view, "DRAM", ctypes.addressof(ctypes.c_char.from_buffer(view)), view.nbytes, 0


def _extent(address, size, device, memory):
    if (type(address) is not int or type(size) is not int or type(device) is not int
            or not 0 < address or not 0 < size <= sys.maxsize
            or address + size > 2 * sys.maxsize + 1 or not 0 <= device < 2**31
            or memory not in ("DRAM", "VRAM") or (memory == "DRAM" and device)):
        raise ValueError("invalid NIXL region")


# A lost Python reference, garbage collection, exception or timeout cannot
# authorize release of a registered buffer. Quarantine uncertain operations.
_registered = set()


class NixlUcx:
    """One agent and one registration per operation. Explicit close required."""

    def __init__(self, name, data, *, enabled=False, trusted_peer=False, verified_route=False):
        if enabled is not True or trusted_peer is not True or verified_route is not True:
            raise PermissionError("NIXL route not admitted")
        _name(name)
        self._thread = threading.current_thread()
        self._name = name
        self._buffer, self._kind, address, size, device = _region(data)
        _extent(address, size, device, self._kind)
        self._desc = address, size, device
        api = importlib.import_module("nixl._api")
        config = api.nixl_agent_config(backends=["UCX"], enable_listen_thread=False)
        self._agent = api.nixl_agent(name, config)
        if "UCX" not in self._agent.backends:
            raise RuntimeError("NIXL UCX plugin unavailable")
        self._state = "registering"
        _registered.add(self)
        self._registration = self._agent.register_memory(
            [(*self._desc, "")], mem_type=self._kind, backends=["UCX"])
        self._state = "ready"

    def _require(self, *states):
        if threading.current_thread() is not self._thread or self._state not in states:
            raise RuntimeError("invalid NIXL owner or transfer state")

    def _peer(self, peer, operation):
        _name(peer)
        if peer == self._name or operation not in ("READ", "WRITE"):
            raise ValueError("invalid peer or operation")

    def offer(self, peer, operation):
        """Grant one whole-buffer operation to this authenticated initiator."""
        self._require("ready")
        self._peer(peer, operation)
        metadata = self._agent.get_partial_agent_metadata(
            self._registration, inc_conn_info=True, backends=["UCX"])
        if type(metadata) is not bytes or not metadata:
            raise RuntimeError("missing NIXL metadata")
        grant = Offer(self._name, peer, operation, secrets.token_bytes(16), self._kind,
                      *self._desc, metadata)
        self._expected = _receipt(grant)
        self._state = "exported"
        return grant

    def post(self, peer, operation, grant):
        """Initiate once. After submission there is no automatic retry."""
        self._require("ready")
        self._peer(peer, operation)
        if (type(grant) is not Offer or grant.exporter != peer or grant.initiator != self._name
                or grant.operation != operation or grant.size != self._desc[1]
                or type(grant.lease) is not bytes or len(grant.lease) != 16
                or type(grant.metadata) is not bytes or not grant.metadata):
            raise ValueError("offer does not match this operation")
        _extent(grant.address, grant.size, grant.device, grant.memory)
        self._state = "preparing"
        self._remote = self._agent.add_remote_agent(grant.metadata)
        if self._remote not in (peer, peer.encode("ascii")):
            raise RuntimeError("NIXL metadata names another agent")
        self._local_list = self._agent.get_xfer_descs([self._desc], mem_type=self._kind)
        self._remote_list = self._agent.get_xfer_descs(
            [(grant.address, grant.size, grant.device)], mem_type=grant.memory)
        self._handle = self._agent.initialize_xfer(
            operation, self._local_list, self._remote_list, self._remote, backends=["UCX"])
        self._expected = _receipt(grant)
        self._state = "unconfirmed"
        self._status = self._agent.transfer(self._handle)
        self._state = "posted"

    def poll(self) -> Receipt | None:
        """Return None while pending. Only a confirmed release yields a receipt."""
        self._require("posted", "done")
        if self._state == "done":
            return self._expected
        if self._status == "PROC":
            self._status = self._agent.check_xfer_state(self._handle)
        if self._status == "PROC":
            return None
        if self._status != "DONE":
            self._state = "unconfirmed"
            raise RuntimeError("NIXL completion unconfirmed")
        # A release refusal leaves the same handle valid. Poll again, without
        # reposting or dropping either registration.
        self._agent.release_xfer_handle(self._handle)
        self._state = "disconnecting"
        if not self._agent.remove_remote_agent(self._remote):
            raise RuntimeError("NIXL remote invalidation failed")
        self._state = "done"
        return self._expected

    def confirm(self, receipt):
        """Exporter receives a matching receipt through its trusted channel."""
        self._require("exported")
        if type(receipt) is not Receipt or receipt != self._expected:
            raise ValueError("unexpected NIXL completion receipt")
        self._state = "confirmed"

    def close(self):
        self._require("ready", "confirmed", "done", "closed")
        if self._state == "closed":
            return
        self._state = "closing"
        self._agent.deregister_memory(self._registration, backends=["UCX"])
        self._registration = self._handle = self._agent = None
        if isinstance(self._buffer, memoryview):
            self._buffer.release()
        self._buffer = None
        self._state = "closed"
        _registered.remove(self)
