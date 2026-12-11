"""Tests for UnitreeG1Node common verbs (Task 2.5 — robot.* family).

Covers robot.get_capabilities, robot.heartbeat, robot.estop,
robot.release_control. All E-stop-ish behaviour maps to
LocoClient.Damp() (FSM 1), per spec Appendix B lines 485-488.

LocoClient + MotionSwitcherClient are stubbed via FakeLocoClient and
FakeMotionSwitcherClient; the recording dora node records emitted
cmd_response + safety_event outputs.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict

import pyarrow as pa
import pytest

from tests.fakes import FakeLocoClient, FakeMotionSwitcherClient

from unitree_g1_node.node import UnitreeG1Node


# ---- helpers ----


class _RecordingDora:
    def __init__(self) -> None:
        self.outputs: dict[str, list[dict]] = defaultdict(list)

    def send_output(self, name: str, pa_array, metadata=None) -> None:
        for raw in pa_array.to_pylist():
            self.outputs[name].append(json.loads(raw))


def _request_envelope(
    verb: str,
    target: str = "unitree-g1-001",
    *,
    params: dict | None = None,
    request_id: str | None = None,
    cmd_token: str | None = None,
) -> dict:
    return {
        "envelope_version": "1.0",
        "spec_version": "1.0.0",
        "verb": verb,
        "target": target,
        "request_id": request_id if request_id is not None else f"req-{uuid.uuid4()}",
        "ts": "2026-05-21T00:00:00Z",
        "auth": {"cmd_token": cmd_token} if cmd_token else {},
        "params": params or {},
    }


def _input_event(envelope: dict) -> dict:
    return {
        "type": "INPUT",
        "id": "cmd_request",
        "value": pa.array([json.dumps(envelope)]),
    }


def _last_response(fake: _RecordingDora) -> dict:
    responses = fake.outputs["cmd_response"]
    assert responses, "no cmd_response published"
    return responses[-1]


@pytest.fixture
def node_factory(monkeypatch):
    monkeypatch.setenv("ROBOT_ID", "unitree-g1-001")
    monkeypatch.setenv("HEARTBEAT_TIMEOUT_MS", "500")

    def _build(**kw):
        loco = FakeLocoClient()
        ms = FakeMotionSwitcherClient()
        n = UnitreeG1Node(
            loco_client=loco,
            motion_switcher=ms,
            controller_guard=None,
            **kw,
        )
        return n, loco, ms

    return _build


# ---- get_capabilities ----


def test_get_capabilities_returns_required_fields(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.get_capabilities")), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["code"] == "0"
    data = r["data"]
    for field in (
        "spec_version", "robot_id", "vendor", "model", "node_version",
        "commands", "streams",
    ):
        assert field in data, f"missing field: {field}"
    assert data["vendor"] == "unitree"
    assert data["model"] == "g1"
    assert data["robot_id"] == "unitree-g1-001"


def test_get_capabilities_lists_four_common_verbs(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.get_capabilities")), fake)

    verbs = {c["verb"] for c in _last_response(fake)["data"]["commands"]}
    assert {"robot.get_capabilities", "robot.heartbeat",
            "robot.estop", "robot.release_control"}.issubset(verbs)


def test_get_capabilities_advertises_spec_v1_safety_tiers(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()
    node.on_event(_input_event(_request_envelope("robot.get_capabilities")), fake)
    tiers = {c["verb"]: c.get("safety_tier") for c in _last_response(fake)["data"]["commands"]}
    assert tiers["robot.get_capabilities"] == "observe"
    assert tiers["robot.heartbeat"] == "observe"
    assert tiers["robot.estop"] == "emergency_override"
    assert tiers["robot.release_control"] == "emergency_override"
    assert tiers["vendor.unitree.g1.fsm.get_id"] == "observe"
    assert tiers["vendor.unitree.g1.motion_switcher.check"] == "observe"
    assert tiers["vendor.unitree.g1.loco.move"] == "safe_motion"
    assert tiers["vendor.unitree.g1.loco.wave_hand"] == "safe_motion"
    assert tiers["vendor.unitree.g1.lowcmd.stand_ready"] == "full_actuation"
    assert tiers["vendor.unitree.g1.lowcmd.set_pose"] == "full_actuation"
    assert all(t in {"observe", "safe_motion", "full_actuation", "emergency_override"} for t in tiers.values())


def test_get_capabilities_safety_advertises_damp_as_estop(node_factory):
    """Per spec Appendix B line 525-528: G1 estop_action = 'Damp() / FSM 1'."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.get_capabilities")), fake)

    safety = _last_response(fake)["data"]["safety"]
    assert safety["heartbeat_timeout_ms"] == 500
    assert "Damp" in safety["estop_action"]
    assert "Damp" in safety["release_action"]


# ---- heartbeat ----


def test_heartbeat_returns_int_deadline_ms(node_factory, monkeypatch):
    monkeypatch.setenv("HEARTBEAT_TIMEOUT_MS", "500")
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.heartbeat")), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["ok"] is True
    assert isinstance(r["data"]["deadline_ms"], int)
    assert r["data"]["deadline_ms"] == 500


# ---- estop ----


def test_estop_calls_damp_exactly_once(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.estop")), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["applied"] is True
    # LocoClient.Damp() was the safe-stop call
    damp_calls = [c for c in loco.calls if c[0] == "Damp"]
    assert len(damp_calls) == 1, f"expected exactly one Damp(), got {damp_calls}"
    # And the fake updated its fsm_id to DAMP (1)
    assert loco.fsm_id == 1


def test_estop_publishes_estop_triggered_safety_event(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "robot.estop",
        cmd_token="ctrl-X",
    )), fake)

    events = fake.outputs["safety_event"]
    assert len(events) >= 1
    event = events[-1]
    assert event["payload"]["event"] == "estop_triggered"
    assert event["payload"]["controller"] == "ctrl-X"
    assert event["stream"] == "robot.safety_event"
    assert event["schema"] == "robot.safety_event.v1"
    # §7.3 stream envelope wrap fields
    for f in ("envelope_version", "spec_version", "source", "seq", "ts"):
        assert f in event, f"missing stream envelope field: {f}"


def test_estop_idempotent(node_factory):
    """Two estops both succeed and return applied=True."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.estop", request_id="e1")), fake)
    node.on_event(_input_event(_request_envelope("robot.estop", request_id="e2")), fake)

    responses = fake.outputs["cmd_response"]
    assert len(responses) == 2
    assert all(r["ok"] for r in responses)
    assert all(r["data"]["applied"] is True for r in responses)


# ---- release_control ----


def test_release_control_noop_when_not_holder(node_factory):
    """release_control by a non-holder still returns applied=True (no-op).

    No Damp() call should occur (no slot to drop).
    """
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope("robot.release_control")), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["applied"] is True
    assert [c for c in loco.calls if c[0] == "Damp"] == []
    # No controller_lost event when no slot held.
    assert fake.outputs.get("safety_event", []) == []


def test_release_control_as_holder_calls_damp_and_drops_slot(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    # Force a slot holder so release_control engages.
    node._slot_holder = "ctrl-A"

    node.on_event(_input_event(_request_envelope(
        "robot.release_control",
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["applied"] is True
    # Slot dropped
    assert node._slot_holder is None
    # Damp() called as safe-stop
    damp_calls = [c for c in loco.calls if c[0] == "Damp"]
    assert len(damp_calls) == 1
    # controller_lost safety event emitted
    events = fake.outputs["safety_event"]
    assert any(e["payload"]["event"] == "controller_lost" for e in events)
    assert any(e["payload"].get("controller") == "ctrl-A" for e in events)


def test_release_control_with_null_auth_is_noop(node_factory):
    """envelope with auth: null does not crash; returns applied=True."""
    node, _, _ = node_factory()
    fake = _RecordingDora()
    env = _request_envelope("robot.release_control")
    env["auth"] = None  # explicit null, distinct from missing

    node.on_event(_input_event(env), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["code"] == "0"
    assert r["data"]["applied"] is True
