"""Verb-handler tests for vendor.unitree.g1.lowcmd.* (Phase 2 — Path B)."""

from __future__ import annotations

import pytest

from unitree_g1_node._lowcmd import G1_NUM_MOTOR, LowCmdController, Off
from unitree_g1_node._offline_sdk import (
    FakeLocoClient,
    FakeLowCmd,
    FakeLowCmdPublisher,
    FakeLowStateSub,
    FakeMotionSwitcherClient,
)
from unitree_g1_node.node import UnitreeG1Node


def _make_node(*, with_lowcmd: bool = True, monkeypatch=None) -> UnitreeG1Node:
    if monkeypatch is not None:
        monkeypatch.setenv("ROBOT_ID", "unitree-g1-test")
    lowcmd = None
    if with_lowcmd:
        lowcmd = LowCmdController(
            publisher=FakeLowCmdPublisher(),
            lowstate_provider=FakeLowStateSub(),
            low_cmd_factory=FakeLowCmd,
            crc_fn=lambda _: 0,
        )
        # Don't actually spin the thread in tests — set_routine() is what
        # the handlers exercise. The thread itself is unit-tested via the
        # routine-level tests in test_lowcmd_module.py.
    return UnitreeG1Node(
        loco_client=FakeLocoClient(),
        motion_switcher=FakeMotionSwitcherClient(),
        lowstate_sub=FakeLowStateSub(),
        lowcmd_controller=lowcmd,
    )


def _envelope(verb: str, params: dict | None = None) -> dict:
    return {
        "envelope_version": "1.0",
        "spec_version":     "1.0.0",
        "verb":             verb,
        "target":           "unitree-g1-test",
        "request_id":       "r-test",
        "ts":               "2026-05-23T22:00:00.000Z",
        "auth":             {"cmd_token": "test-tok"},
        "params":           params or {},
    }


def test_disable_sets_routine_to_off(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    resp = node._handlers["vendor.unitree.g1.lowcmd.disable"](
        params={}, envelope=_envelope("vendor.unitree.g1.lowcmd.disable"), dora_node=None,
    )
    assert resp == {"ok": True, "routine": "off"}
    assert node._lowcmd.current_routine_name == "off"


def test_hold_zero_default_duration(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    resp = node._handlers["vendor.unitree.g1.lowcmd.hold_zero"](
        params={}, envelope=_envelope("vendor.unitree.g1.lowcmd.hold_zero"), dora_node=None,
    )
    assert resp["ok"] is True
    assert resp["routine"] == "hold_pose"
    assert resp["target"] == "zero"
    assert resp["duration_s"] == 3.0
    assert node._lowcmd.current_routine_name == "hold_pose"


def test_hold_zero_custom_duration(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    resp = node._handlers["vendor.unitree.g1.lowcmd.hold_zero"](
        params={"duration_s": 5.0},
        envelope=_envelope("vendor.unitree.g1.lowcmd.hold_zero", {"duration_s": 5.0}),
        dora_node=None,
    )
    assert resp["duration_s"] == 5.0


def test_hold_zero_rejects_non_positive_duration(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    with pytest.raises(Exception) as exc_info:
        node._handlers["vendor.unitree.g1.lowcmd.hold_zero"](
            params={"duration_s": 0},
            envelope=_envelope("vendor.unitree.g1.lowcmd.hold_zero", {"duration_s": 0}),
            dora_node=None,
        )
    assert "duration_s" in str(exc_info.value)


def test_hold_zero_rejects_bool_as_duration(monkeypatch):
    # Python bools are ints; we reject them explicitly.
    node = _make_node(monkeypatch=monkeypatch)
    with pytest.raises(Exception) as exc_info:
        node._handlers["vendor.unitree.g1.lowcmd.hold_zero"](
            params={"duration_s": True},
            envelope=_envelope("vendor.unitree.g1.lowcmd.hold_zero", {"duration_s": True}),
            dora_node=None,
        )
    assert "must be a number" in str(exc_info.value)


def test_swing_ankles_default_params(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    resp = node._handlers["vendor.unitree.g1.lowcmd.swing_ankles"](
        params={}, envelope=_envelope("vendor.unitree.g1.lowcmd.swing_ankles"), dora_node=None,
    )
    assert resp["ok"] is True
    assert resp["routine"] == "swing_ankles"
    assert resp["cycle_s"] == 1.0
    assert resp["max_pitch_deg"] == 30.0
    assert resp["max_roll_deg"] == 10.0
    assert node._lowcmd.current_routine_name == "swing_ankles"


def test_swing_ankles_custom_amplitude(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    resp = node._handlers["vendor.unitree.g1.lowcmd.swing_ankles"](
        params={"cycle_s": 0.5, "max_pitch_deg": 15.0},
        envelope=_envelope("vendor.unitree.g1.lowcmd.swing_ankles",
                           {"cycle_s": 0.5, "max_pitch_deg": 15.0}),
        dora_node=None,
    )
    assert resp["cycle_s"] == 0.5
    assert resp["max_pitch_deg"] == 15.0
    # max_roll_deg defaulted
    assert resp["max_roll_deg"] == 10.0


def test_set_pose_requires_29_joints(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    # Wrong length
    with pytest.raises(Exception) as exc_info:
        node._handlers["vendor.unitree.g1.lowcmd.set_pose"](
            params={"q": [0.0, 0.0, 0.0]},
            envelope=_envelope("vendor.unitree.g1.lowcmd.set_pose"),
            dora_node=None,
        )
    assert "29" in str(exc_info.value)


def test_set_pose_accepts_full_29(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    q = [0.1 * i for i in range(G1_NUM_MOTOR)]
    resp = node._handlers["vendor.unitree.g1.lowcmd.set_pose"](
        params={"q": q, "duration_s": 2.0},
        envelope=_envelope("vendor.unitree.g1.lowcmd.set_pose"),
        dora_node=None,
    )
    assert resp["ok"] is True
    assert resp["target"] == "custom"
    assert resp["duration_s"] == 2.0


def test_set_pose_rejects_non_list(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    with pytest.raises(Exception) as exc_info:
        node._handlers["vendor.unitree.g1.lowcmd.set_pose"](
            params={"q": "not a list"},
            envelope=_envelope("vendor.unitree.g1.lowcmd.set_pose"),
            dora_node=None,
        )
    assert "list" in str(exc_info.value)


def test_lowcmd_verbs_without_controller_vendor_unreachable(monkeypatch):
    """All lowcmd verbs return VENDOR_UNREACHABLE if no LowCmdController is wired."""
    node = _make_node(with_lowcmd=False, monkeypatch=monkeypatch)
    for verb in (
        "vendor.unitree.g1.lowcmd.disable",
        "vendor.unitree.g1.lowcmd.hold_zero",
        "vendor.unitree.g1.lowcmd.swing_ankles",
    ):
        with pytest.raises(Exception) as exc_info:
            node._handlers[verb](
                params={"q": [0.0] * 29} if verb == "vendor.unitree.g1.lowcmd.set_pose" else {},
                envelope=_envelope(verb),
                dora_node=None,
            )
        assert "VENDOR_UNREACHABLE" in str(exc_info.value) or "LowCmdController" in str(exc_info.value)


# ---- routine swap exercises the controller end-to-end (no thread) -----

def test_set_routine_atomically_swaps():
    publisher = FakeLowCmdPublisher()
    sub = FakeLowStateSub()
    ctrl = LowCmdController(
        publisher=publisher,
        lowstate_provider=sub,
        low_cmd_factory=FakeLowCmd,
        crc_fn=lambda _: 0,
    )
    assert ctrl.current_routine_name == "off"

    from unitree_g1_node._lowcmd import HoldPose
    ctrl.set_routine(HoldPose(target_q=[0.0] * G1_NUM_MOTOR))
    assert ctrl.current_routine_name == "hold_pose"


def test_capabilities_advert_includes_lowcmd_verbs(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    advert = node._h_get_capabilities(params={}, envelope=_envelope("robot.get_capabilities"),
                                       dora_node=None)
    verbs = {c["verb"] for c in advert["commands"]}
    assert {
        "vendor.unitree.g1.lowcmd.disable",
        "vendor.unitree.g1.lowcmd.hold_zero",
        "vendor.unitree.g1.lowcmd.stand_ready",
        "vendor.unitree.g1.lowcmd.swing_ankles",
        "vendor.unitree.g1.lowcmd.set_pose",
    }.issubset(verbs)


def test_stand_ready_sets_routine_with_correct_target(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    resp = node._handlers["vendor.unitree.g1.lowcmd.stand_ready"](
        params={}, envelope=_envelope("vendor.unitree.g1.lowcmd.stand_ready"),
        dora_node=None,
    )
    assert resp["ok"] is True
    assert resp["routine"] == "hold_pose"
    assert resp["target"] == "stand_ready"
    assert resp["duration_s"] == 3.0
    assert node._lowcmd.current_routine_name == "hold_pose"


def test_stand_ready_custom_duration(monkeypatch):
    node = _make_node(monkeypatch=monkeypatch)
    resp = node._handlers["vendor.unitree.g1.lowcmd.stand_ready"](
        params={"duration_s": 5.5},
        envelope=_envelope("vendor.unitree.g1.lowcmd.stand_ready", {"duration_s": 5.5}),
        dora_node=None,
    )
    assert resp["duration_s"] == 5.5


def test_stand_ready_pose_constant_shape():
    """STAND_READY_POSE is 29 elements matching the G1 motor count."""
    from unitree_g1_node._lowcmd import G1_NUM_MOTOR, STAND_READY_POSE
    assert len(STAND_READY_POSE) == G1_NUM_MOTOR


def test_stand_ready_keyframe_qpos_includes_pelvis():
    """The helper that builds the scene's <keyframe> qpos prepends pelvis pose."""
    from unitree_g1_node._lowcmd import (
        G1_NUM_MOTOR,
        STAND_READY_POSE,
        stand_ready_keyframe_qpos,
    )
    q = stand_ready_keyframe_qpos()
    # 7 base values (x, y, z, qw, qx, qy, qz) + 29 joints
    assert len(q) == 7 + G1_NUM_MOTOR
    # Last 29 values should match STAND_READY_POSE exactly
    assert q[7:] == list(STAND_READY_POSE)
    # Pelvis z > 0 (off the ground) and quaternion identity
    assert q[2] > 0.5
    assert q[3] == 1.0  # qw
    assert q[4] == 0.0 and q[5] == 0.0 and q[6] == 0.0
