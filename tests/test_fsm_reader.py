"""The read-only FSM reader (GetFsmId only), its poller, and how the driver uses the samples."""

import json
import logging
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import fake_unitree_sdk2py
import unitree_g1_node._fsm_reader as fsm_reader_mod
import unitree_g1_node.rnc1 as rnc1
from test_rnc1_mode import MS, Rig, request
from unitree_g1_node._fsm_reader import FsmPoller, FsmReader, FsmSample
from unitree_g1_node.g1_23dof_dex1 import BODY_MOTOR_INDICES

POLLER_THREAD = "unitree-g1-fsm-poller"


@pytest.fixture
def sdk(monkeypatch):
    return fake_unitree_sdk2py.install(monkeypatch)


def test_fsm_reader_registers_only_get_fsm_id(sdk):
    reader = FsmReader()
    (client,) = sdk.rpc_clients
    assert isinstance(client, fake_unitree_sdk2py.rpc.Client)
    assert (client.service_name, client.lease, client.api_version) == ("sport", False, "1.0.0.0")
    assert client.registered == [7001]
    assert client.timeout == pytest.approx(0.2)
    assert reader.read() == 500
    assert sdk.rpc_calls == [(7001, "{}")]
    assert sdk.motion_constructed == [] and sdk.motion_calls == []
    assert sdk.publishers == [] and sdk.subscribers == []

    source = Path(fsm_reader_mod.__file__).read_text()
    for word in ("LocoClient", "SetFsmId", "7101"):
        assert word not in source


def test_fsm_reader_module_imports_without_the_sdk():
    assert "unitree_sdk2py" not in fsm_reader_mod.__dict__


@pytest.mark.parametrize(
    "reply",
    [
        (3104, None),
        (3104, json.dumps({"data": 500})),
        TimeoutError("rpc timeout"),
        (0, "x"),
        (0, json.dumps({"data": "1"})),
        (0, json.dumps({"data": True})),
        (0, json.dumps({"data": 1.0})),
        (0, json.dumps([500])),
        (0, None),
        RuntimeError("dds gone"),
    ],
    ids=[
        "code-3104", "code-3104-with-data", "timeout", "not-json", "data-str",
        "data-bool", "data-float", "not-object", "no-data", "raises",
    ],
)
def test_fsm_reader_none_on_error_timeout_or_garbage(sdk, reply):
    reader = FsmReader()
    sdk.rpc_reply = reply
    assert reader.read() is None


class _Reader:
    def __init__(self, values):
        self.values = list(values)

    def read(self):
        value = self.values.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value


def test_fsm_poller_caches_each_read_with_its_request_time():
    now = [1_000 * MS]
    poller = FsmPoller(_Reader([500, None, RuntimeError("boom"), 801]), clock=lambda: now[0])
    assert poller.sample() is None
    assert poller.poll_once() == FsmSample(500, 1_000 * MS)
    now[0] += 500 * MS
    poller.poll_once()
    assert poller.sample() == FsmSample(None, 1_500 * MS)  # a failed read replaces the last good one
    now[0] += 500 * MS
    assert poller.poll_once() == FsmSample(None, 2_000 * MS)  # a raising reader is a failed read
    now[0] += 500 * MS
    assert poller.poll_once() == FsmSample(801, 2_500 * MS)


def test_fsm_poller_thread_polls_every_period_and_stops():
    reads = []

    class Reader:
        def read(self):
            reads.append(time.monotonic())
            return 500

    poller = FsmPoller(Reader(), period_s=0.05)
    poller.start()
    try:
        deadline = time.monotonic() + 2.0
        while len(reads) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(reads) >= 3
        assert poller.sample().fsm_id == 500
        assert POLLER_THREAD in {t.name for t in threading.enumerate()}
    finally:
        poller.stop()
    assert POLLER_THREAD not in {t.name for t in threading.enumerate()}
    gaps = np.diff(reads[:3])
    assert np.all(gaps >= 0.04)


@pytest.mark.parametrize("case", ["no_sample", "rpc_error", "stale", "fresh"])
def test_driver_rejects_mode_when_fsm_unavailable_or_stale(sdk, case):
    holder = {}
    rig = Rig(backend_kind="hardware", fsm=lambda clock: holder["poller"].sample(), allowlist=frozenset({500}))
    holder["poller"] = poller = FsmPoller(FsmReader(), clock=rig.clock)
    if case == "rpc_error":
        sdk.rpc_reply = (3104, None)
    if case != "no_sample":
        poller.poll_once()
    if case == "stale":
        rig.clock.advance(1001)
    elif case == "fresh":
        rig.clock.advance(1000)  # exactly 1 s old is still valid
    rig.send("mode", request(rig, "arm_sdk", id="g-1"))
    status = rig.status
    if case == "fresh":
        assert status["grant_id"] == "g-1" and status["mode_reject"] is None
    else:
        assert status["grant_id"] is None
        assert status["mode_reject"] == {"id": "g-1", "reason": "fsm_unavailable"}


# -- build_node wiring ------------------------------------------------------------------


def _send(node, out, port, obj):
    node.on_event({"type": "INPUT", "id": port, "value": pa.array([json.dumps(obj)]), "metadata": {}}, out)


def _tick(node, out):
    node.on_event({"type": "INPUT", "id": "tick", "value": pa.array([], type=pa.null()), "metadata": {}}, out)


@pytest.fixture
def closing():
    """Nodes to close at teardown, so a failed assertion cannot leak the poller thread."""
    nodes = []
    yield nodes
    for node in nodes:
        node.close()
    assert POLLER_THREAD not in {t.name for t in threading.enumerate()}


def _hardware_node(sdk, monkeypatch, closing, clock):
    monkeypatch.setattr(rnc1, "device_identity", lambda iface, body_ip: f"g1-mac:{iface}")
    monkeypatch.setattr(socket, "if_nameindex", lambda: [(1, "lo"), (2, "fake0")])
    env = {
        "UNITREE_G1_BACKEND": "hardware", "DDS_NETWORK_INTERFACE": "fake0",
        "UNITREE_G1_FSM_ALLOWLIST": "500",
    }
    node = rnc1.build_node(env, clock=clock)
    closing.append(node)
    deadline = time.monotonic() + 2.0
    while not sdk.rpc_calls and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sdk.rpc_calls, "the hardware node never polled the FSM"
    assert sdk.factory_init == [(0, "fake0")]
    joints = {motor: 0.0 for motor in BODY_MOTOR_INDICES}
    assert sdk.deliver("rt/lowstate", sdk.lowstate(joints))
    for side in ("left", "right"):
        assert sdk.deliver(f"rt/dex1/{side}/state", sdk.motor_states(5.4))
    sent = []
    _tick(node, lambda *a: sent.append(a))
    return node


@pytest.mark.parametrize("reply, granted", [((0, json.dumps({"data": 500})), True), ((3104, None), False)])
def test_hardware_build_node_polls_the_fsm_for_grants(sdk, monkeypatch, closing, reply, granted):
    sdk.rpc_reply = reply
    # The node's clock runs 100 s ahead of the monotonic clock: a sample stamped by any
    # other clock would be 100 s old and rejected, so a grant proves the poller shares it.
    offset_ns = 100_000 * MS
    clock = lambda: time.monotonic_ns() + offset_ns  # noqa: E731
    node = _hardware_node(sdk, monkeypatch, closing, clock)
    status = node.status()
    assert (status["backend"], status["fault"], status["device_id"]) == ("hardware", None, "g1-mac:fake0")
    request = {
        "id": "g-1", "mode": "arm_sdk", "epoch": status["epoch"], "boot_id": status["boot_id"],
        "issued_ns": clock(),
    }
    _send(node, lambda *a: None, "mode", request)
    status = node.status()
    if granted:
        assert status["grant_id"] == "g-1", status["mode_reject"]
    else:
        assert status["mode_reject"] == {"id": "g-1", "reason": "fsm_unavailable"}
    assert all(c.registered == [7001] for c in sdk.rpc_clients)
    assert sdk.motion_constructed == [] and sdk.motion_calls == []
    node.close()
    assert POLLER_THREAD not in {t.name for t in threading.enumerate()}


@pytest.mark.parametrize(
    "iface, fault",
    [
        (None, "network_interface_unset"),
        ("", "network_interface_unset"),
        (" \t", "network_interface_unset"),
        ("fake1", "network_interface_unknown:fake1"),
        ("fake", "network_interface_unknown:fake"),
        (" fake0", "network_interface_unknown: fake0"),
    ],
)
def test_hardware_build_node_without_a_named_interface_faults_before_dds(
    sdk, monkeypatch, closing, caplog, iface, fault,
):
    monkeypatch.setattr(socket, "if_nameindex", lambda: [(1, "lo"), (2, "fake0")])
    env = {"UNITREE_G1_BACKEND": "hardware", "UNITREE_G1_FSM_ALLOWLIST": "500"}
    if iface is not None:
        env["DDS_NETWORK_INTERFACE"] = iface
    with caplog.at_level(logging.ERROR, logger="unitree_g1_node.rnc1"):
        node = rnc1.build_node(env)
    closing.append(node)
    assert POLLER_THREAD not in {t.name for t in threading.enumerate()}
    _tick(node, lambda *a: None)
    status = node.status()
    assert (status["state"], status["fault"]) == ("FAULT", fault)
    assert (status["backend"], status["device_id"], status["recoverable"]) == ("hardware", None, False)
    assert sdk.factory_init == []
    assert sdk.publishers == [] and sdk.subscribers == [] and sdk.rpc_clients == []
    assert "DDS_NETWORK_INTERFACE" in caplog.text


@pytest.mark.parametrize("iface", [None, "", "fake1"])
def test_fake_build_node_ignores_the_interface(closing, iface):
    env = {"UNITREE_G1_BACKEND": "fake"}
    if iface is not None:
        env["DDS_NETWORK_INTERFACE"] = iface
    node = rnc1.build_node(env)
    closing.append(node)
    _tick(node, lambda *a: None)
    status = node.status()
    assert (status["backend"], status["fault"]) == ("fake", None)


def test_fake_build_node_has_no_fsm_poller(closing):
    closing.append(rnc1.build_node({"UNITREE_G1_BACKEND": "fake"}))
    assert POLLER_THREAD not in {t.name for t in threading.enumerate()}
