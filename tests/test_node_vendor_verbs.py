"""Tests for UnitreeG1Node vendor verbs (Task 2.5).

Covers all 15 vendor verbs across loco / fsm / motion_switcher / audio
families, per spec Appendix B lines 494-509. Each handler validates
params BEFORE claiming the motion slot (lesson from A2 1B.7) so a
malformed call cannot leak the slot to a never-completing caller.
"""

from __future__ import annotations

import json
import uuid
from collections import defaultdict

import pyarrow as pa
import pytest

from tests.fakes import FakeLocoClient, FakeMotionSwitcherClient

from unitree_g1_node.client.types import G1FsmId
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


def _call_names(fake) -> list[str]:
    return [c[0] for c in fake.calls]


# ---- loco.start / damp / stand_up / sit ----


def test_loco_start_calls_start_and_updates_fsm_id(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.start", cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert "Start" in _call_names(loco)
    assert r["data"]["fsm_id"] == G1FsmId.NORMAL.value
    assert node._current_fsm_id == G1FsmId.NORMAL.value


def test_loco_damp_calls_damp_and_clears_slot(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()
    node._slot_holder = "ctrl-X"

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.damp", cmd_token="ctrl-Y",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert "Damp" in _call_names(loco)
    # Slot dropped even when the caller didn't own it (damp is the safety
    # bail-out, not a transactional verb).
    assert node._slot_holder is None
    assert r["data"]["fsm_id"] == G1FsmId.DAMP.value


def test_loco_stand_up_calls_stand_up_and_updates_fsm_id(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.stand_up", cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert "StandUp" in _call_names(loco)
    assert r["data"]["fsm_id"] == G1FsmId.STAND_UP.value


def test_loco_sit_calls_sit_and_updates_fsm_id(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.sit", cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert "Sit" in _call_names(loco)
    assert r["data"]["fsm_id"] == G1FsmId.SIT.value


# ---- loco.move ----


def test_loco_move_requires_vx_vy_vyaw(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    # missing vyaw
    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.move",
        params={"vx": 0.1, "vy": 0.0},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "INVALID_PARAMS"
    assert "vyaw" in r["msg"]


def test_loco_move_rejects_nonfinite(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.move",
        params={"vx": float("inf"), "vy": 0.0, "vyaw": 0.0},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "INVALID_PARAMS"


def test_loco_move_success_records_call(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.move",
        params={"vx": 0.2, "vy": -0.1, "vyaw": 0.5},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["ok"] is True
    move_calls = [c for c in loco.calls if c[0] == "Move"]
    assert len(move_calls) == 1
    name, args, kwargs = move_calls[0]
    assert args == (0.2, -0.1, 0.5)
    assert kwargs == {"continous_move": True}
    assert node._last_velocity == (0.2, -0.1, 0.5)


def test_loco_move_validation_runs_before_slot_claim(node_factory):
    """Validation BEFORE slot claim — bad params can't leak slot (A2 1B.7 lesson)."""
    node, _, _ = node_factory()
    fake = _RecordingDora()

    # missing vx — should fail INVALID_PARAMS without claiming
    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.move",
        params={"vy": 0.0, "vyaw": 0.0},
        cmd_token="ctrl-A",
    )), fake)
    assert node._slot_holder is None


def test_loco_move_busy_when_held_by_other(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    # First caller claims
    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.move",
        params={"vx": 0.0, "vy": 0.0, "vyaw": 0.0},
        cmd_token="ctrl-A",
    )), fake)
    assert _last_response(fake)["ok"] is True
    # Second caller blocked
    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.move",
        params={"vx": 0.1, "vy": 0.0, "vyaw": 0.0},
        cmd_token="ctrl-B",
    )), fake)
    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "CONTROLLER_BUSY"


# ---- loco.stop_move ----


def test_loco_stop_move_calls_stop_move(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()
    node._last_velocity = (0.5, 0.0, 0.0)

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.stop_move", cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert "StopMove" in _call_names(loco)
    assert node._last_velocity == (0.0, 0.0, 0.0)


# ---- loco.set_stand_height ----


def test_loco_set_stand_height_requires_height(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.set_stand_height",
        params={},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "INVALID_PARAMS"


def test_loco_set_stand_height_rejects_out_of_bounds(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.set_stand_height",
        params={"height_m": 1.5},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "VENDOR_ERROR"
    assert r["data"]["vendor_code"] == "OUT_OF_BOUNDS"


def test_loco_set_stand_height_success(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.set_stand_height",
        params={"height_m": 0.7},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    set_calls = [c for c in loco.calls if c[0] == "SetStandHeight"]
    assert set_calls == [("SetStandHeight", (0.7,), {})]
    assert r["data"]["height_m"] == 0.7


# ---- loco.set_balance_mode ----


def test_loco_set_balance_mode_rejects_invalid(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.set_balance_mode",
        params={"mode": 9},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "INVALID_PARAMS"


def test_loco_set_balance_mode_success(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.set_balance_mode",
        params={"mode": 1},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["mode"] == 1
    set_calls = [c for c in loco.calls if c[0] == "SetBalanceMode"]
    assert set_calls == [("SetBalanceMode", (1,), {})]


# ---- loco.wave_hand / shake_hand ----


def test_loco_wave_hand_smoke(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.wave_hand",
        params={"turn_flag": True},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    wave_calls = [c for c in loco.calls if c[0] == "WaveHand"]
    assert wave_calls == [("WaveHand", (True,), {})]


def test_loco_shake_hand_smoke(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.loco.shake_hand",
        params={"stage": 2},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["stage"] == 2
    shake_calls = [c for c in loco.calls if c[0] == "ShakeHand"]
    assert shake_calls == [("ShakeHand", (2,), {})]


# ---- fsm.get_id / set_id ----


def test_fsm_get_id_returns_int(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()
    loco.fsm_id = 500

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.fsm.get_id",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["fsm_id"] == 500
    assert isinstance(r["data"]["fsm_id"], int)


def test_fsm_set_id_updates_fake(node_factory):
    node, loco, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.fsm.set_id",
        params={"fsm_id": 4},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["fsm_id"] == 4
    assert loco.fsm_id == 4
    assert node._current_fsm_id == 4


def test_fsm_set_id_requires_int(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.fsm.set_id",
        params={"fsm_id": "abc"},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "INVALID_PARAMS"


# ---- motion_switcher ----


def test_motion_switcher_check_returns_current_mode(node_factory):
    node, _, ms = node_factory()
    ms.current_mode = "normal"
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.motion_switcher.check",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["current_mode"] == "normal"


def test_motion_switcher_select_rejects_unknown(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.motion_switcher.select",
        params={"mode": "bogus"},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "INVALID_PARAMS"


def test_motion_switcher_select_success(node_factory):
    node, _, ms = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.motion_switcher.select",
        params={"mode": "ai_sport"},
        cmd_token="ctrl-A",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["mode"] == "ai_sport"
    assert ms.current_mode == "ai_sport"


def test_motion_switcher_release_calls_release_mode(node_factory):
    node, _, ms = node_factory()
    ms.current_mode = "normal"
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.motion_switcher.release",
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert "ReleaseMode" in [c[0] for c in ms.calls]


# ---- audio.set_silent ----


def test_audio_set_silent_requires_silent_param(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.audio.set_silent",
        params={},
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "INVALID_PARAMS"


def test_audio_set_silent_rejects_non_bool(node_factory):
    node, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.audio.set_silent",
        params={"silent": 1},  # int, not bool
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is False
    assert r["code"] == "INVALID_PARAMS"


def test_audio_set_silent_success(node_factory):
    node, _, ms = node_factory()
    fake = _RecordingDora()

    node.on_event(_input_event(_request_envelope(
        "vendor.unitree.g1.audio.set_silent",
        params={"silent": True},
    )), fake)

    r = _last_response(fake)
    assert r["ok"] is True
    assert r["data"]["silent"] is True
    set_calls = [c for c in ms.calls if c[0] == "SetSilent"]
    assert set_calls == [("SetSilent", (True,), {})]
