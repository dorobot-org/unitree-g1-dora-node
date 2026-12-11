"""Tests for UnitreeG1Node lifecycle: start (advert), state stream, FSM stream,
watchdog tick, and spec §11 safety events.

Task 2.6 — verifies start(), stop(), publish_state_once(), publish_fsm_once(),
tick_watchdog_once(), and the deadman_timeout / estop_triggered /
controller_lost / state_read_failed / vendor_unreachable wrappings.

Fakes are imported from tests/fakes.py (FakeLocoClient,
FakeMotionSwitcherClient, FakeLowStateSub). The recording dora node
mirrors the pattern used by test_node_envelope / test_node_common_verbs.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict

import pyarrow as pa
import pytest

from tests.fakes import FakeLocoClient, FakeLowStateSub, FakeMotionSwitcherClient

from unitree_g1_node.client.types import G1Imu, G1LowState, G1MotorState
from unitree_g1_node.node import UnitreeG1Node


# ---- helpers ----


class _RecordingDora:
    """Minimal dora Node stand-in. Records send_output calls per port."""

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


@pytest.fixture
def node_factory(monkeypatch):
    """Factory that builds UnitreeG1Node with injectable fakes."""
    monkeypatch.setenv("ROBOT_ID", "unitree-g1-001")
    monkeypatch.setenv("HEARTBEAT_TIMEOUT_MS", "500")

    def _build(*, with_lowstate_sub: bool = False, **kw):
        loco = kw.pop("loco", FakeLocoClient())
        ms = kw.pop("ms", FakeMotionSwitcherClient())
        lowstate_sub = FakeLowStateSub() if with_lowstate_sub else None
        n = UnitreeG1Node(
            loco_client=loco,
            motion_switcher=ms,
            lowstate_sub=lowstate_sub,
            controller_guard=None,
            **kw,
        )
        return n, loco, ms, lowstate_sub

    return _build


# ---- 1. start() — capabilities advert ----


def test_start_publishes_capabilities_advert_once(node_factory):
    """start() emits exactly one capabilities envelope with the §10 fields
    and advert.commands count == 19 (4 common + 15 vendor)."""
    node, _, _, _ = node_factory()
    fake = _RecordingDora()
    node.start(fake)
    node.stop()
    caps = fake.outputs["capabilities"]
    assert len(caps) == 1
    advert = caps[0]
    # Spec §10 required fields
    assert advert["spec_version"] == "1.0.0"
    assert advert["robot_id"] == "unitree-g1-001"
    assert advert["vendor"] == "unitree"
    assert advert["model"] == "g1"
    assert "node_version" in advert
    # 4 common + 21 vendor (10 loco + 2 fsm + 3 motion_switcher + 1 audio + 5 lowcmd) = 25
    assert len(advert["commands"]) == 25
    # Streams list mentions robot.state + robot.state.fsm + robot.safety_event
    names = [s["name"] for s in advert["streams"]]
    assert "robot.state" in names
    assert "robot.state.fsm" in names
    assert "robot.safety_event" in names


# ---- 2. start() is idempotent ----


def test_start_is_idempotent(node_factory):
    """Second start() call publishes no extra advert."""
    node, _, _, _ = node_factory()
    fake = _RecordingDora()
    node.start(fake)
    node.start(fake)
    node.stop()
    assert len(fake.outputs["capabilities"]) == 1


# ---- 3. publish_state_once — happy path ----


def _make_lowstate(motors_n: int = 3) -> G1LowState:
    """Tiny G1LowState for tests — 3 motors keeps assertions readable."""
    return G1LowState(
        mode_machine=4,
        tick=12345,
        imu=G1Imu(
            accelerometer=[0.0, 0.0, 9.8],
            gyroscope=[0.01, 0.02, 0.03],
            quaternion=[1.0, 0.0, 0.0, 0.0],
            rpy=[0.0, 0.0, 0.0],
            temperature=37,
        ),
        motors=[G1MotorState(q=0.1 * i, dq=0.0, tau_est=0.0, temperature=30, mode=1)
                for i in range(motors_n)],
    )


def test_publish_state_once_emits_state_envelope(node_factory):
    """Successful lowstate read → §7.3 envelope on `state` with
    stream='robot.state' and schema='vendor.unitree.g1.lowstate.v1'."""
    node, _, _, sub = node_factory(with_lowstate_sub=True)
    sub.inject(_make_lowstate())
    fake = _RecordingDora()

    node.publish_state_once(fake)

    states = fake.outputs["state"]
    assert len(states) == 1
    env = states[0]
    assert env["envelope_version"] == "1.0"
    assert env["spec_version"] == "1.0.0"
    assert env["source"] == "unitree-g1-001"
    assert env["stream"] == "robot.state"
    assert env["schema"] == "vendor.unitree.g1.lowstate.v1"
    assert env["seq"] == 1
    p = env["payload"]
    assert p["mode_machine"] == 4
    assert p["tick"] == 12345
    assert len(p["motors"]) == 3
    assert p["imu"]["temperature"] == 37


# ---- 4. publish_state_once with no sub wired ----


def test_publish_state_once_no_lowstate_emits_safety_events(node_factory):
    """No DDS sub wired → state_read_failed + vendor_unreachable (once)."""
    node, _, _, _ = node_factory(with_lowstate_sub=False)
    fake = _RecordingDora()

    node.publish_state_once(fake)

    states = fake.outputs.get("state", [])
    events = fake.outputs["safety_event"]
    assert states == []
    # Expect both state_read_failed AND vendor_unreachable (first failure)
    event_names = [e["payload"]["event"] for e in events]
    assert "state_read_failed" in event_names
    assert "vendor_unreachable" in event_names
    # Both envelopes have the §7.3 wrap
    for e in events:
        assert e["stream"] == "robot.safety_event"
        assert e["schema"] == "robot.safety_event.v1"


# ---- 5. vendor_unreachable only once per episode ----


def test_vendor_unreachable_only_once_per_episode(node_factory):
    """Three consecutive failures emit vendor_unreachable exactly once."""
    node, _, _, _ = node_factory(with_lowstate_sub=False)
    fake = _RecordingDora()

    for _ in range(3):
        node.publish_state_once(fake)

    events = fake.outputs["safety_event"]
    unreachable = [e for e in events if e["payload"]["event"] == "vendor_unreachable"]
    assert len(unreachable) == 1, (
        f"expected 1 vendor_unreachable, got {len(unreachable)}"
    )
    # state_read_failed however fires every poll (3 of them)
    sr_failed = [e for e in events if e["payload"]["event"] == "state_read_failed"]
    assert len(sr_failed) == 3


# ---- 6. vendor_unreachable rearms after recovery ----


def test_vendor_unreachable_rearms_after_recovery(node_factory):
    """Fail, succeed, fail → vendor_unreachable fires on second failure."""
    node, _, _, sub = node_factory(with_lowstate_sub=True)
    fake = _RecordingDora()

    # 1. Fail — sub.latest() returns None initially? Actually, FakeLowStateSub
    # starts with _latest=None which is "no message yet" = quiet skip. To get
    # an actual failure we make the sub raise on .latest().
    class _RaisingSub:
        def latest(self):
            raise RuntimeError("DDS reader closed")

    raising = _RaisingSub()
    node._lowstate_sub = raising
    node.publish_state_once(fake)   # 1st failure → state_read_failed + vendor_unreachable

    # 2. Succeed — swap back to the good sub, inject a state
    node._lowstate_sub = sub
    sub.inject(_make_lowstate())
    node.publish_state_once(fake)   # success → gate re-arms

    # 3. Fail again
    node._lowstate_sub = raising
    node.publish_state_once(fake)   # 2nd failure → vendor_unreachable again

    events = fake.outputs["safety_event"]
    unreachable = [e for e in events if e["payload"]["event"] == "vendor_unreachable"]
    assert len(unreachable) == 2, (
        f"vendor_unreachable did not re-arm after recovery; got {len(unreachable)}"
    )


# ---- 7. publish_fsm_once happy path ----


def test_publish_fsm_once_emits_fsm_envelope(node_factory):
    """FSM poll publishes vendor.unitree.g1.fsm.v1 envelope on `state` port."""
    loco = FakeLocoClient()
    loco.fsm_id = 4
    loco.fsm_mode = 0
    loco.balance_mode = 1
    node, _, _, _ = node_factory(loco=loco)
    fake = _RecordingDora()

    node.publish_fsm_once(fake)

    states = fake.outputs["state"]
    assert len(states) == 1
    env = states[0]
    assert env["stream"] == "robot.state.fsm"
    assert env["schema"] == "vendor.unitree.g1.fsm.v1"
    assert env["payload"]["fsm_id"] == 4
    assert env["payload"]["fsm_mode"] == 0
    assert env["payload"]["balance_mode"] == 1


# ---- 8. publish_fsm_once silent on loco failure ----


def test_publish_fsm_once_silent_on_loco_failure(node_factory):
    """FSM poll failure is silent — no safety event, no `state` output.

    FSM is secondary state; state_read_failed is reserved for the lowstate
    path so apps can distinguish "alive but FSM RPC flaky" from "vanished".
    """
    loco = FakeLocoClient(raises=RuntimeError("DDS timeout on GetFsmId"))
    node, _, _, _ = node_factory(loco=loco)
    fake = _RecordingDora()

    node.publish_fsm_once(fake)

    assert fake.outputs.get("state", []) == []
    assert fake.outputs.get("safety_event", []) == []


# ---- 9. tick_watchdog_once — no fire when unarmed ----


def test_tick_watchdog_no_fire_unarmed(node_factory):
    """Fresh node (no slot claimed) — tick does NOT fire."""
    node, _, _, _ = node_factory()
    fake = _RecordingDora()
    fired = node.tick_watchdog_once(fake)
    assert fired is False
    assert fake.outputs.get("safety_event", []) == []


# ---- 10. tick_watchdog_once — fires after motion claim + heartbeat lapse ----


def test_tick_watchdog_fires_after_motion_then_lapse(node_factory):
    """After claiming the slot via a motion verb and letting the watchdog
    lapse, the next tick MUST publish deadman_timeout with controller =
    the cmd_token of the slot holder (spec §11, C-1 fix)."""
    node, loco, _, _ = node_factory()
    fake = _RecordingDora()

    # Claim the slot via vendor.unitree.g1.loco.move with cmd_token="ctrl-X"
    node.on_event(
        _input_event(_request_envelope(
            "vendor.unitree.g1.loco.move",
            params={"vx": 0.0, "vy": 0.0, "vyaw": 0.0, "continuous_move": True},
            request_id="req-claim-1",
            cmd_token="ctrl-X",
        )),
        fake,
    )
    # Sanity: response was OK
    assert fake.outputs["cmd_response"][-1]["ok"] is True
    # Slot is held by ctrl-X
    assert node._slot_holder == "ctrl-X"
    # Clear previous outputs so we can assert on the deadman event in isolation
    fake.outputs.clear()

    # Backdate _last_beat so the next tick exceeds the 500 ms timeout
    node._watchdog._last_beat = time.monotonic() - 5.0

    fired = node.tick_watchdog_once(fake)
    assert fired is True
    events = fake.outputs["safety_event"]
    assert len(events) == 1
    assert events[0]["payload"]["event"] == "deadman_timeout"
    # C-1: controller identity preserved (not None — _on_deadman clears the
    # slot BEFORE we get here, so this confirms the snapshot-before-tick fix)
    assert events[0]["payload"]["controller"] == "ctrl-X"
    # Envelope wrap
    assert events[0]["stream"] == "robot.safety_event"
    assert events[0]["schema"] == "robot.safety_event.v1"


# ---- 11. estop publishes estop_triggered with §7.3 envelope ----


def test_estop_publishes_estop_triggered_with_payload_event_wrap(node_factory):
    """robot.estop → §7.3 envelope on safety_event with payload.event ==
    "estop_triggered" (NOT a top-level event field — spec §11 keeps the
    event name inside the payload, the envelope carries seq/stream/etc)."""
    node, _, _, _ = node_factory()
    fake = _RecordingDora()

    node.on_event(
        _input_event(_request_envelope(
            "robot.estop",
            request_id="req-estop-1",
            cmd_token="user-1",
        )),
        fake,
    )

    events = fake.outputs["safety_event"]
    assert len(events) == 1
    e = events[0]
    # §7.3 envelope wrap
    assert e["envelope_version"] == "1.0"
    assert e["spec_version"] == "1.0.0"
    assert e["source"] == "unitree-g1-001"
    assert e["stream"] == "robot.safety_event"
    assert e["schema"] == "robot.safety_event.v1"
    # event name lives inside payload, NOT top-level
    assert "event" not in e
    assert e["payload"]["event"] == "estop_triggered"
    assert e["payload"]["controller"] == "user-1"


# ---- 12. release_control as holder publishes controller_lost ----


def test_release_control_as_holder_publishes_controller_lost(node_factory):
    """Claim the slot, then release_control by the same holder → publishes
    controller_lost safety event with controller=holder."""
    node, _, _, _ = node_factory()
    fake = _RecordingDora()

    # Claim slot via stand_up
    node.on_event(
        _input_event(_request_envelope(
            "vendor.unitree.g1.loco.stand_up",
            request_id="req-claim-1",
            cmd_token="ctrl-Y",
        )),
        fake,
    )
    fake.outputs.clear()

    # Release as the holder
    node.on_event(
        _input_event(_request_envelope(
            "robot.release_control",
            request_id="req-release-1",
            cmd_token="ctrl-Y",
        )),
        fake,
    )

    events = fake.outputs["safety_event"]
    assert len(events) == 1
    e = events[0]
    # §7.3 envelope wrap
    assert e["stream"] == "robot.safety_event"
    assert e["schema"] == "robot.safety_event.v1"
    # event lives inside payload
    assert e["payload"]["event"] == "controller_lost"
    assert e["payload"]["controller"] == "ctrl-Y"


# ---- 13. stop signals workers ----


def test_stop_signals_workers(node_factory):
    """stop() drains the worker list and clears _started."""
    node, _, _, _ = node_factory()
    fake = _RecordingDora()
    node.start(fake)
    assert node._workers, "expected workers running after start()"
    node.stop()
    assert node._workers == []
    assert node._started is False


# ---- main() is implemented ----


def test_main_is_defined_and_not_a_stub():
    """main() must be defined and the NotImplementedError stub removed."""
    import inspect

    from unitree_g1_node.node import main
    assert callable(main)
    src = inspect.getsource(main)
    assert "NotImplementedError" not in src, "main() is still a stub"
    # Verify the lazy dora import pattern is present
    assert "from dora import Node" in src
    # Verify the offline-disable env hook
    assert "UNITREE_G1_DISABLE_DDS" in src
